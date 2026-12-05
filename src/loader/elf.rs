use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::backend::CpuBackend;
use goblin::elf::header::EM_AARCH64;
use goblin::elf::program_header::{PF_R, PF_W, PF_X, PT_DYNAMIC, PT_LOAD, PT_PHDR};
use goblin::elf::reloc::{
    R_AARCH64_ABS64, R_AARCH64_GLOB_DAT, R_AARCH64_JUMP_SLOT, R_AARCH64_RELATIVE,
};
use goblin::elf::section_header::{SHN_UNDEF, SHN_XINDEX, SHT_STRTAB};
use goblin::elf::Elf;
use unicorn_engine::unicorn_const::Prot;

use crate::error::{EmuError, EmuResult};
use crate::memory::{align_up, MemoryManager, PAGE_SIZE};

const ELF64_EHDR_SIZE: usize = 64;
const ELF64_PHDR_SIZE: usize = 56;
const ELF64_SHDR_SIZE: usize = 64;

#[inline]
fn read_u16_at(bytes: &[u8], offset: usize, little_endian: bool) -> Option<u16> {
    let end = offset.checked_add(2)?;
    let raw: [u8; 2] = bytes.get(offset..end)?.try_into().ok()?;
    Some(if little_endian {
        u16::from_le_bytes(raw)
    } else {
        u16::from_be_bytes(raw)
    })
}

#[inline]
fn read_u32_at(bytes: &[u8], offset: usize, little_endian: bool) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let raw: [u8; 4] = bytes.get(offset..end)?.try_into().ok()?;
    Some(if little_endian {
        u32::from_le_bytes(raw)
    } else {
        u32::from_be_bytes(raw)
    })
}

#[inline]
fn read_u64_at(bytes: &[u8], offset: usize, little_endian: bool) -> Option<u64> {
    let end = offset.checked_add(8)?;
    let raw: [u8; 8] = bytes.get(offset..end)?.try_into().ok()?;
    Some(if little_endian {
        u64::from_le_bytes(raw)
    } else {
        u64::from_be_bytes(raw)
    })
}

#[inline]
fn write_u16_at(bytes: &mut [u8], offset: usize, value: u16, little_endian: bool) -> bool {
    let Some(end) = offset.checked_add(2) else {
        return false;
    };
    let Some(dst) = bytes.get_mut(offset..end) else {
        return false;
    };
    let raw = if little_endian {
        value.to_le_bytes()
    } else {
        value.to_be_bytes()
    };
    dst.copy_from_slice(&raw);
    true
}

#[inline]
fn write_u64_at(bytes: &mut [u8], offset: usize, value: u64, little_endian: bool) -> bool {
    let Some(end) = offset.checked_add(8) else {
        return false;
    };
    let Some(dst) = bytes.get_mut(offset..end) else {
        return false;
    };
    let raw = if little_endian {
        value.to_le_bytes()
    } else {
        value.to_be_bytes()
    };
    dst.copy_from_slice(&raw);
    true
}

/// 修正部分加固/保护 ELF 中“运行时可用、静态解析器不可用”的头部布局。
///
/// 典型手法：
/// 1. `e_shstrndx` 指向一个 `SHT_NOBITS`（而非 `SHT_STRTAB`）的节，且该节
///    `sh_offset = 0, sh_size = 文件大小`，诱导 goblin 把整个文件当字符串表扫描；
/// 2. `PT_DYNAMIC.p_offset` 指向一份截断的诱饵动态表，真正的 `DT_STRTAB`/
///    `DT_SYMTAB`/`DT_RELA` 等只存在于 `p_vaddr` 经 `PT_LOAD` 映射后的位置。
///
/// bionic 按 `PT_LOAD.p_vaddr` 映射 `PT_DYNAMIC`，不依赖节头表，也不使用
/// `PT_DYNAMIC.p_offset`，所以这类 so 在 Android 上仍能加载。这里只在内存副本上
/// 规范化头部，磁盘文件保持不变。
pub(crate) fn normalize_elf_for_parsing(bytes: &mut [u8]) {
    if bytes.len() < ELF64_EHDR_SIZE || !bytes.starts_with(b"\x7fELF") {
        return;
    }
    // 仅处理 64 位 ELF；runidbg 的加载路径本身只支持 AArch64 64 位。
    if bytes[4] != 2 {
        return;
    }
    let little_endian = match bytes[5] {
        1 => true,
        2 => false,
        _ => return,
    };

    let Some(e_phoff) = read_u64_at(bytes, 32, little_endian) else {
        return;
    };
    let Some(e_shoff) = read_u64_at(bytes, 40, little_endian) else {
        return;
    };
    let Some(e_phentsize) = read_u16_at(bytes, 54, little_endian) else {
        return;
    };
    let Some(e_phnum) = read_u16_at(bytes, 56, little_endian) else {
        return;
    };
    let Some(e_shentsize) = read_u16_at(bytes, 58, little_endian) else {
        return;
    };
    let Some(e_shnum) = read_u16_at(bytes, 60, little_endian) else {
        return;
    };
    let Some(e_shstrndx) = read_u16_at(bytes, 62, little_endian) else {
        return;
    };

    // 1) 校验节头表与 e_shstrndx 指向的字符串表；不合法时按“无节头 ELF”解析。
    //    goblin 对 e_shoff == 0 的处理就是返回空节头表，正好跳过伪造的 shstrtab。
    if e_shoff != 0 {
        let mut section_table_ok = e_shentsize as usize == ELF64_SHDR_SIZE;

        if section_table_ok {
            if let Ok(shoff) = usize::try_from(e_shoff) {
                let shnum = if e_shnum == 0 {
                    // 扩展节头数量：真实数量保存在 section[0].sh_size。
                    read_u64_at(bytes, shoff + 32, little_endian).unwrap_or(0)
                } else {
                    e_shnum as u64
                };
                let table_end = (ELF64_SHDR_SIZE as u64)
                    .checked_mul(shnum)
                    .and_then(|table_size| e_shoff.checked_add(table_size));
                section_table_ok = table_end.is_some_and(|end| end <= bytes.len() as u64);

                let shstrndx = e_shstrndx as u32;
                if section_table_ok && shstrndx != SHN_UNDEF && shstrndx != SHN_XINDEX {
                    if shnum == 0 || shstrndx as u64 >= shnum {
                        section_table_ok = false;
                    } else if let Some(sh) = shoff.checked_add(shstrndx as usize * ELF64_SHDR_SIZE)
                    {
                        let sh_type = read_u32_at(bytes, sh + 4, little_endian);
                        let sh_offset = read_u64_at(bytes, sh + 24, little_endian);
                        let sh_size = read_u64_at(bytes, sh + 32, little_endian);
                        section_table_ok = match (sh_type, sh_offset, sh_size) {
                            (Some(sh_type), Some(sh_offset), Some(sh_size)) => {
                                sh_type == SHT_STRTAB
                                    && sh_offset
                                        .checked_add(sh_size)
                                        .is_some_and(|end| end <= bytes.len() as u64)
                            }
                            _ => false,
                        };
                    } else {
                        section_table_ok = false;
                    }
                }
            } else {
                section_table_ok = false;
            }
        }

        if !section_table_ok {
            write_u64_at(bytes, 40, 0, little_endian);
            write_u16_at(bytes, 58, 0, little_endian);
            write_u16_at(bytes, 60, 0, little_endian);
            write_u16_at(bytes, 62, 0, little_endian);
        }
    }

    // 2) 修正 PT_DYNAMIC.p_offset：用 PT_LOAD 的 p_offset/p_vaddr 反算真实文件偏移。
    if e_phoff == 0 || e_phnum == 0 || e_phentsize as usize != ELF64_PHDR_SIZE {
        return;
    }
    let Ok(phoff) = usize::try_from(e_phoff) else {
        return;
    };
    let Some(ph_table_size) = (e_phentsize as usize).checked_mul(e_phnum as usize) else {
        return;
    };
    let Some(ph_table_end) = phoff.checked_add(ph_table_size) else {
        return;
    };
    if ph_table_end > bytes.len() {
        return;
    }

    let mut loads: Vec<(u64, u64, u64)> = Vec::new();
    for idx in 0..e_phnum as usize {
        let ph = phoff + idx * ELF64_PHDR_SIZE;
        let Some(p_type) = read_u32_at(bytes, ph, little_endian) else {
            return;
        };
        if p_type != PT_LOAD {
            continue;
        }
        let (Some(p_offset), Some(p_vaddr), Some(p_filesz), Some(p_memsz)) = (
            read_u64_at(bytes, ph + 8, little_endian),
            read_u64_at(bytes, ph + 16, little_endian),
            read_u64_at(bytes, ph + 32, little_endian),
            read_u64_at(bytes, ph + 40, little_endian),
        ) else {
            return;
        };
        if p_filesz <= p_memsz {
            loads.push((p_offset, p_vaddr, p_memsz));
        }
    }

    for idx in 0..e_phnum as usize {
        let ph = phoff + idx * ELF64_PHDR_SIZE;
        let Some(p_type) = read_u32_at(bytes, ph, little_endian) else {
            return;
        };
        if p_type != PT_DYNAMIC {
            continue;
        }
        let (Some(p_offset), Some(p_vaddr), Some(p_filesz)) = (
            read_u64_at(bytes, ph + 8, little_endian),
            read_u64_at(bytes, ph + 16, little_endian),
            read_u64_at(bytes, ph + 32, little_endian),
        ) else {
            return;
        };
        if p_filesz == 0 {
            continue;
        }
        for &(load_offset, load_vaddr, load_memsz) in &loads {
            let Some(load_end) = load_vaddr.checked_add(load_memsz) else {
                continue;
            };
            let Some(dynamic_end) = p_vaddr.checked_add(p_filesz) else {
                continue;
            };
            if p_vaddr < load_vaddr || dynamic_end > load_end {
                continue;
            }
            let Some(real_offset) = load_offset.checked_add(p_vaddr - load_vaddr) else {
                continue;
            };
            if real_offset != p_offset
                && real_offset
                    .checked_add(p_filesz)
                    .is_some_and(|end| end <= bytes.len() as u64)
            {
                write_u64_at(bytes, ph + 8, real_offset, little_endian);
            }
            break;
        }
    }
}

/// 已加载的 ELF 模块元数据
#[derive(Debug, Clone)]
pub struct LoadedModule {
    pub name: String,
    pub base_addr: u64,
    pub image_size: u64,
    /// 映射到内存中的 ELF Program Header 表首地址（供 `dl_iterate_phdr` 填充 `dlpi_phdr`）
    pub phdr_addr: u64,
    /// ELF Program Header 条目数（`e_phnum`，供 `dl_iterate_phdr` 填充 `dlpi_phnum`）
    pub phnum: u16,
    /// 导出符号表：符号名 -> 运行时绝对虚拟地址
    pub symbols: HashMap<String, u64>,
    /// `DT_NEEDED` 依赖库列表
    pub needed: Vec<String>,
    /// `DT_INIT` 与 `DT_INIT_ARRAY` 构造器绝对地址列表（按执行顺序）
    pub init_array: Vec<u64>,
}

impl LoadedModule {
    /// 按名称查找导出函数/全局变量地址
    pub fn find_symbol(&self, name: &str) -> EmuResult<u64> {
        self.symbols
            .get(name)
            .copied()
            .ok_or_else(|| EmuError::SymbolNotFound(name.to_string()))
    }
}

/// 精简版 ARM64 ELF Loader（保留 v0.1 简洁接口，供单模块快速加载）
pub struct ElfLoader;

impl ElfLoader {
    /// 从文件路径加载 Android ARM64 `.so`
    pub fn load_so<B: CpuBackend + ?Sized>(
        uc: &mut B,
        mem: &mut MemoryManager,
        path: impl AsRef<Path>,
        base_addr: u64,
    ) -> EmuResult<LoadedModule> {
        let path_ref = path.as_ref();
        let bytes = fs::read(path_ref)?;
        let name = path_ref
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown.so")
            .to_string();
        Self::load_bytes(uc, mem, &bytes, name, base_addr)
    }

    /// 从内存字节切片加载 Android ARM64 ELF 并完成基础重定位
    pub fn load_bytes<B: CpuBackend + ?Sized>(
        uc: &mut B,
        mem: &mut MemoryManager,
        bytes: &[u8],
        name: String,
        base_addr: u64,
    ) -> EmuResult<LoadedModule> {
        let mut normalized = bytes.to_vec();
        normalize_elf_for_parsing(&mut normalized);
        let elf = Elf::parse(&normalized)?;

        // 1. 校验架构与位宽：必须为 64-bit AArch64 ELF
        if !elf.is_64 || elf.header.e_machine != EM_AARCH64 {
            return Err(EmuError::InvalidElf(format!(
                "仅支持 64 位 AArch64 ELF (is_64={}, e_machine={})",
                elf.is_64, elf.header.e_machine
            )));
        }

        // 2. 遍历并映射所有 PT_LOAD 段
        let vma_label = format!("/data/local/tmp/{name}");
        let max_vaddr = map_pt_load_segments(uc, mem, &elf, &normalized, base_addr, &vma_label)?;

        // 3. 解析 .dynsym 导出符号表
        let symbols = extract_dynsyms(&elf, base_addr);

        // 4. 处理基础重定位 (.rela.dyn 与 .rela.plt)
        let all_relocs = elf.dynrelas.iter().chain(elf.pltrelocs.iter());
        for reloc in all_relocs {
            let patch_addr = base_addr + reloc.r_offset;
            let addend = reloc.r_addend.unwrap_or(0);

            match reloc.r_type {
                R_AARCH64_RELATIVE => {
                    let target = base_addr.wrapping_add_signed(addend);
                    mem.write_u64(uc, patch_addr, target)?;
                }
                R_AARCH64_GLOB_DAT | R_AARCH64_ABS64 | R_AARCH64_JUMP_SLOT => {
                    if let Some(sym) = elf.dynsyms.get(reloc.r_sym) {
                        if sym.st_value != 0 {
                            let sym_addr = base_addr + sym.st_value;
                            let target = sym_addr.wrapping_add_signed(addend);
                            mem.write_u64(uc, patch_addr, target)?;
                        }
                    }
                }
                _ => {}
            }
        }

        let needed = elf.libraries.iter().map(|s| s.to_string()).collect();
        let init_array = extract_init_array(uc, mem, &elf, base_addr)?;
        let (phdr_addr, phnum) = compute_phdr_vaddr(&elf, base_addr);

        Ok(LoadedModule {
            name,
            base_addr,
            image_size: align_up(max_vaddr, PAGE_SIZE),
            phdr_addr,
            phnum,
            symbols,
            needed,
            init_array,
        })
    }
}

/// 计算 ELF Program Header 表在内存中的虚拟地址与条目数 `(dlpi_phdr, dlpi_phnum)`
///
/// 严格校验整张 Program Header 表 `[off, off + phnum * e_phentsize)` 完整落于已映射 `PT_LOAD` 段内，
/// 避免返回未映射或被截断的悬空地址。
pub(crate) fn compute_phdr_vaddr(elf: &Elf<'_>, base_addr: u64) -> (u64, u16) {
    let phnum = elf.header.e_phnum;
    let phentsize = elf.header.e_phentsize as u64;
    if phnum == 0 || phentsize != 56 {
        return (0, 0);
    }
    let Some(table_size) = u64::from(phnum).checked_mul(phentsize) else {
        return (0, 0);
    };
    let is_vaddr_backed = |vaddr: u64| -> bool {
        let Some(vend) = vaddr.checked_add(table_size) else {
            return false;
        };
        elf.program_headers.iter().any(|load| {
            let backed = load.p_filesz.min(load.p_memsz);
            load.p_type == PT_LOAD
                && backed > 0
                && vaddr >= load.p_vaddr
                && load
                    .p_vaddr
                    .checked_add(backed)
                    .is_some_and(|load_end| vend <= load_end)
        })
    };
    if let Some(ph) = elf.program_headers.iter().find(|p| p.p_type == PT_PHDR) {
        if is_vaddr_backed(ph.p_vaddr) {
            return (base_addr.wrapping_add(ph.p_vaddr), phnum);
        }
    }
    let phoff = elf.header.e_phoff;
    let Some(ph_end) = phoff.checked_add(table_size) else {
        return (0, 0);
    };
    for ph in &elf.program_headers {
        let backed = ph.p_filesz.min(ph.p_memsz);
        if ph.p_type == PT_LOAD
            && backed > 0
            && phoff >= ph.p_offset
            && ph
                .p_offset
                .checked_add(backed)
                .is_some_and(|seg_end| ph_end <= seg_end)
        {
            return (
                base_addr
                    .wrapping_add(ph.p_vaddr)
                    .wrapping_add(phoff - ph.p_offset),
                phnum,
            );
        }
    }
    (0, 0)
}

/// 映射 ELF 中所有 `PT_LOAD` 段并返回最高虚拟地址偏移
pub(crate) fn map_pt_load_segments<B: CpuBackend + ?Sized>(
    uc: &mut B,
    mem: &mut MemoryManager,
    elf: &Elf<'_>,
    bytes: &[u8],
    base_addr: u64,
    vma_label: &str,
) -> EmuResult<u64> {
    // 预先全量校验所有 PT_LOAD 段的文件范围与虚拟地址算术，避免中途报错留下脏页
    for ph in &elf.program_headers {
        if ph.p_type != PT_LOAD || ph.p_memsz == 0 {
            continue;
        }
        if ph.p_filesz > ph.p_memsz {
            return Err(EmuError::InvalidElf(format!(
                "PT_LOAD 段 filesz(0x{:x}) 大于 memsz(0x{:x})",
                ph.p_filesz, ph.p_memsz
            )));
        }
        let seg_end_rel = ph.p_vaddr.checked_add(ph.p_memsz).ok_or_else(|| {
            EmuError::InvalidElf(format!(
                "PT_LOAD 段虚拟地址溢出: vaddr=0x{:x}, memsz=0x{:x}",
                ph.p_vaddr, ph.p_memsz
            ))
        })?;
        base_addr.checked_add(seg_end_rel).ok_or_else(|| {
            EmuError::InvalidElf(format!(
                "PT_LOAD 段装载地址溢出: base=0x{base_addr:x}, end_rel=0x{seg_end_rel:x}"
            ))
        })?;
        if ph.p_filesz > 0 {
            let file_end = ph.p_offset.checked_add(ph.p_filesz).ok_or_else(|| {
                EmuError::InvalidElf(format!(
                    "PT_LOAD 段文件偏移溢出: offset=0x{:x}, filesz=0x{:x}",
                    ph.p_offset, ph.p_filesz
                ))
            })?;
            if file_end > bytes.len() as u64 {
                return Err(EmuError::InvalidElf(format!(
                    "PT_LOAD 段越界: offset=0x{:x}, filesz=0x{:x}",
                    ph.p_offset, ph.p_filesz
                )));
            }
        }
    }

    let mut max_vaddr: u64 = 0;
    for ph in &elf.program_headers {
        if ph.p_type != PT_LOAD || ph.p_memsz == 0 {
            continue;
        }

        let seg_vaddr = base_addr + ph.p_vaddr;
        let perms = elf_flags_to_prot(ph.p_flags);

        mem.map_labeled(uc, seg_vaddr, ph.p_memsz, perms, vma_label, ph.p_offset)?;

        let file_off = ph.p_offset as usize;
        let file_sz = ph.p_filesz as usize;
        if file_sz > 0 {
            let file_end = file_off + file_sz;
            mem.write(uc, seg_vaddr, &bytes[file_off..file_end])?;
        }

        max_vaddr = max_vaddr.max(ph.p_vaddr + ph.p_memsz);
    }
    Ok(max_vaddr)
}

/// 提取 `.dynsym` 中本模块定义的导出符号
pub(crate) fn extract_dynsyms(elf: &Elf<'_>, base_addr: u64) -> HashMap<String, u64> {
    let mut symbols = HashMap::new();
    for sym in elf.dynsyms.iter() {
        if sym.st_value == 0 {
            continue;
        }
        if let Some(sym_name) = elf.dynstrtab.get_at(sym.st_name) {
            if !sym_name.is_empty() {
                symbols.insert(sym_name.to_string(), base_addr + sym.st_value);
            }
        }
    }
    symbols
}

/// 从 `PT_DYNAMIC` 中提取 `DT_INIT` 与 `DT_INIT_ARRAY` 构造器函数地址列表
/// 注意：必须在完成重定位之后调用，因为 `.init_array` 内的指针通常依赖 `R_AARCH64_RELATIVE` 回填
pub(crate) fn extract_init_array<B: CpuBackend + ?Sized>(
    uc: &B,
    mem: &MemoryManager,
    elf: &Elf<'_>,
    base_addr: u64,
) -> EmuResult<Vec<u64>> {
    let mut funcs = Vec::new();
    let Some(dynamic) = &elf.dynamic else {
        return Ok(funcs);
    };

    // 注意：goblin 的 `dynamic.info` 会将部分指针字段做 `vm_to_offset` 转换为文件偏移，
    // 在多段 PT_LOAD（p_vaddr != p_offset）的真实 Android `.so` 上会导致地址错位！
    // 因此直接遍历原始 `dynamic.dyns` 读取未转换的虚拟地址（DT_INIT / DT_INIT_ARRAY / DT_INIT_ARRAYSZ）。
    let mut init_vaddr: u64 = 0;
    let mut init_array_vaddr: u64 = 0;
    let mut init_array_sz: u64 = 0;

    for dyn_entry in &dynamic.dyns {
        match dyn_entry.d_tag {
            goblin::elf::dynamic::DT_INIT => init_vaddr = dyn_entry.d_val,
            goblin::elf::dynamic::DT_INIT_ARRAY => init_array_vaddr = dyn_entry.d_val,
            goblin::elf::dynamic::DT_INIT_ARRAYSZ => init_array_sz = dyn_entry.d_val,
            _ => {}
        }
    }

    if init_vaddr != 0 {
        funcs.push(base_addr + init_vaddr);
    }
    if init_array_vaddr != 0 && init_array_sz > 0 {
        let array_addr = base_addr + init_array_vaddr;
        let count = init_array_sz / 8;
        for i in 0..count {
            let fn_ptr = mem.read_u64(uc, array_addr + i * 8)?;
            // 按 ELF 规范跳过 0 和 -1 (0xFFFF_FFFF_FFFF_FFFF) 哨兵值
            if fn_ptr != 0 && fn_ptr != u64::MAX {
                funcs.push(fn_ptr);
            }
        }
    }

    Ok(funcs)
}

/// 将 ELF ProgramHeader 的 PF_R/PF_W/PF_X 权限位转换为 Unicorn Prot
#[inline]
pub(crate) fn elf_flags_to_prot(flags: u32) -> Prot {
    let mut prot = Prot::NONE;
    if flags & PF_R != 0 {
        prot |= Prot::READ;
    }
    if flags & PF_W != 0 {
        prot |= Prot::WRITE;
    }
    if flags & PF_X != 0 {
        prot |= Prot::EXEC;
    }
    prot
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_protected_elf_with_forged_section_table_and_dynamic_offset() {
        let path =
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("samples/shumei/libsmsdk.so");
        let Ok(mut bytes) = std::fs::read(&path) else {
            return;
        };

        assert!(
            Elf::parse(&bytes).is_err(),
            "伪造节头表应让 goblin 严格解析失败"
        );

        normalize_elf_for_parsing(&mut bytes);
        let elf = Elf::parse(&bytes).expect("规范化后应能解析");

        assert_eq!(elf.soname.as_deref(), Some("libsmsdk.so"));
        assert!(elf.libraries.iter().any(|lib| *lib == "liblog.so"));
        assert!(elf
            .dynsyms
            .iter()
            .any(|sym| elf.dynstrtab.get_at(sym.st_name) == Some("JNI_OnLoad")));
    }
}
