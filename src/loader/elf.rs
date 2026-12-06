use std::borrow::Cow;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

use goblin::elf::header::EM_AARCH64;
use goblin::elf::program_header::{PF_R, PF_W, PF_X, PT_LOAD, PT_PHDR};
use goblin::elf::reloc::{
    R_AARCH64_ABS64, R_AARCH64_GLOB_DAT, R_AARCH64_JUMP_SLOT, R_AARCH64_RELATIVE,
};
use goblin::elf::section_header::{SHT_DYNAMIC, SHT_STRTAB};
use goblin::elf::Elf;
use unicorn_engine::unicorn_const::Prot;
use crate::backend::CpuBackend;

use crate::error::{EmuError, EmuResult};
use crate::memory::{align_up, MemoryManager, PAGE_SIZE};

const ELF64_EHDR_SIZE: usize = 64;
const ELF64_PHDR_SIZE: usize = 56;
const ELF64_SHDR_SIZE: usize = 64;

#[derive(Default)]
struct ElfRepairPlan {
    /// 需要写入 `e_shstrndx` 的新值。
    shstrndx: Option<u16>,
    /// 需要丢弃 section header 表（把 `e_shoff` / `e_shnum` / `e_shstrndx` 清零）。
    drop_section_table: bool,
    /// `PT_DYNAMIC` 修复：`(program header 索引, 原 p_offset, 新 p_offset, 正确 p_vaddr)`。
    dynamic: Option<(usize, u64, u64, u64)>,
}

impl ElfRepairPlan {
    fn has_repairs(&self) -> bool {
        self.shstrndx.is_some() || self.drop_section_table || self.dynamic.is_some()
    }
}

/// 针对加壳 / 内存转储工具产出的“可加载但元数据损坏”的 ELF 做保守修复。
///
/// 典型损坏形态：
/// - `e_shstrndx` 指向 `SHT_NOBITS`（常见于 dump 工具把整文件伪造成 section 1），
///   导致 goblin 把整个文件当字符串表做 UTF-8 校验并报 `invalid utf8`；
/// - `PT_DYNAMIC.p_offset` 指向文件尾部的残缺 dynamic 副本，而 `p_vaddr` 仍指向
///   已被 `PT_LOAD` 映射的真实 dynamic 表。
///
/// 只修改输入字节中 ELF header / program header / section header 的对应字段，返回是否发生修复。
pub(crate) fn repair_elf_metadata(bytes: &mut [u8]) -> bool {
    let plan = analyze_elf_repairs(bytes);
    if !plan.has_repairs() {
        return false;
    }

    if plan.drop_section_table {
        write_u64_le(bytes, 0x28, 0);
        write_u16_le(bytes, 0x3c, 0);
        write_u16_le(bytes, 0x3e, 0);
    } else if let Some(idx) = plan.shstrndx {
        write_u16_le(bytes, 0x3e, idx);
    }

    if let Some((ph_index, old_offset, new_offset, dynamic_vaddr)) = plan.dynamic {
        if let Some(phoff) = read_u64_le(bytes, 0x20) {
            let field = phoff as usize + ph_index * ELF64_PHDR_SIZE + 8;
            write_u64_le(bytes, field, new_offset);
        }
        // 同步 section header 中的 `.dynamic` 描述，避免后续按 section 读取时仍指向残缺副本。
        if let (Some(shoff), Some(shnum)) = (read_u64_le(bytes, 0x28), read_u16_le(bytes, 0x3c)) {
            for i in 0..shnum as usize {
                let base = shoff as usize + i * ELF64_SHDR_SIZE;
                if read_u32_le(bytes, base + 4) == Some(SHT_DYNAMIC)
                    && read_u64_le(bytes, base + 0x18) == Some(old_offset)
                {
                    write_u64_le(bytes, base + 0x10, dynamic_vaddr);
                    write_u64_le(bytes, base + 0x18, new_offset);
                }
            }
        }
    }

    true
}

/// 返回修复后的 ELF 字节流；合法 ELF 不复制原始数据。
pub(crate) fn prepare_elf_bytes(bytes: &[u8]) -> Cow<'_, [u8]> {
    if !analyze_elf_repairs(bytes).has_repairs() {
        return Cow::Borrowed(bytes);
    }
    let mut owned = bytes.to_vec();
    repair_elf_metadata(&mut owned);
    Cow::Owned(owned)
}

fn analyze_elf_repairs(bytes: &[u8]) -> ElfRepairPlan {
    let mut plan = ElfRepairPlan::default();
    if bytes.len() < ELF64_EHDR_SIZE
        || &bytes[0..4] != b"\x7fELF"
        || bytes[4] != 2 // ELFCLASS64
        || bytes[5] != 1 // ELFDATA2LSB
        || read_u16_le(bytes, 0x12) != Some(EM_AARCH64)
    {
        return plan;
    }

    if analyze_section_table_unusable(bytes) {
        plan.drop_section_table = true;
    } else {
        plan.shstrndx = analyze_shstrndx(bytes);
    }
    plan.dynamic = analyze_dynamic(bytes);
    plan
}

/// section header 表本身不可用时返回 true（此时清空 `e_shoff/e_shnum/e_shstrndx` 最安全）。
fn analyze_section_table_unusable(bytes: &[u8]) -> bool {
    let Some(shoff) = read_u64_le(bytes, 0x28) else {
        return false;
    };
    let Some(shnum) = read_u16_le(bytes, 0x3c) else {
        return false;
    };
    if shnum == 0 {
        return false;
    }
    let Some(shentsize) = read_u16_le(bytes, 0x3a) else {
        return false;
    };
    if shentsize as usize != ELF64_SHDR_SIZE {
        return true;
    }
    let Some(table_end) = shoff.checked_add(shnum as u64 * ELF64_SHDR_SIZE as u64) else {
        return true;
    };
    shoff == 0 || table_end > bytes.len() as u64
}

/// 若 `e_shstrndx` 指向的 section 不是合法 `SHT_STRTAB`，尝试改为文件中第一个可用的字符串表；
/// 找不到时改为 0（goblin 会得到空 section 名称表，但不会失败）。
fn analyze_shstrndx(bytes: &[u8]) -> Option<u16> {
    let shoff = read_u64_le(bytes, 0x28)?;
    let shnum = read_u16_le(bytes, 0x3c)?;
    let shstrndx = read_u16_le(bytes, 0x3e)?;
    if shnum == 0 || shoff == 0 {
        return None;
    }
    if shstrndx == 0 {
        // 规范允许 SHN_UNDEF 表示没有 section 名称表。
        return None;
    }
    if is_valid_strtab_section(bytes, shoff, shstrndx) {
        return None;
    }
    for idx in 1..shnum {
        if is_valid_strtab_section(bytes, shoff, idx) {
            return Some(idx);
        }
    }
    Some(0)
}

fn is_valid_strtab_section(bytes: &[u8], shoff: u64, index: u16) -> bool {
    let base = shoff as usize + index as usize * ELF64_SHDR_SIZE;
    if read_u32_le(bytes, base + 4) != Some(SHT_STRTAB) {
        return false;
    }
    let (Some(offset), Some(size)) = (read_u64_le(bytes, base + 0x18), read_u64_le(bytes, base + 0x20)) else {
        return false;
    };
    let Some(end) = offset.checked_add(size) else {
        return false;
    };
    if end > bytes.len() as u64 {
        return false;
    }
    std::str::from_utf8(&bytes[offset as usize..end as usize]).is_ok()
}

/// 检测 `PT_DYNAMIC.p_offset` 是否指向残缺副本，并计算由 `p_vaddr` 经 `PT_LOAD` 映射出的真实偏移。
fn analyze_dynamic(bytes: &[u8]) -> Option<(usize, u64, u64, u64)> {
    let phoff = read_u64_le(bytes, 0x20)?;
    let phentsize = read_u16_le(bytes, 0x36)?;
    let phnum = read_u16_le(bytes, 0x38)?;
    if phnum == 0 || phentsize as usize != ELF64_PHDR_SIZE {
        return None;
    }
    let table_end = phoff.checked_add(phnum as u64 * ELF64_PHDR_SIZE as u64)?;
    if phoff == 0 || table_end > bytes.len() as u64 {
        return None;
    }

    struct LoadSegment {
        offset: u64,
        vaddr: u64,
        filesz: u64,
        memsz: u64,
    }
    let mut loads = Vec::new();
    let mut dynamic: Option<(usize, u64, u64, u64)> = None;
    for i in 0..phnum as usize {
        let base = phoff as usize + i * ELF64_PHDR_SIZE;
        let p_type = read_u32_le(bytes, base)?;
        let p_offset = read_u64_le(bytes, base + 8)?;
        let p_vaddr = read_u64_le(bytes, base + 0x10)?;
        let p_filesz = read_u64_le(bytes, base + 0x20)?;
        let p_memsz = read_u64_le(bytes, base + 0x28)?;
        if p_type == PT_LOAD && p_memsz > 0 {
            loads.push(LoadSegment {
                offset: p_offset,
                vaddr: p_vaddr,
                filesz: p_filesz,
                memsz: p_memsz,
            });
        } else if p_type == goblin::elf::program_header::PT_DYNAMIC {
            dynamic = Some((i, p_offset, p_vaddr, p_filesz));
        }
    }
    let (ph_index, current_offset, dynamic_vaddr, dynamic_size) = dynamic?;
    if dynamic_size == 0 {
        return None;
    }
    if looks_like_complete_dynamic(bytes, current_offset, dynamic_size) {
        return None;
    }

    for load in loads {
        let backed = load.filesz.min(load.memsz);
        if dynamic_vaddr < load.vaddr {
            continue;
        }
        let delta = dynamic_vaddr - load.vaddr;
        if delta.checked_add(dynamic_size)? > backed {
            continue;
        }
        let candidate = load.offset.checked_add(delta)?;
        if candidate == current_offset {
            continue;
        }
        if looks_like_complete_dynamic(bytes, candidate, dynamic_size) {
            return Some((ph_index, current_offset, candidate, dynamic_vaddr));
        }
    }
    None
}

/// 判断给定文件偏移处是否是一份“看起来完整”的 dynamic 表：以 DT_NULL 结束，且包含 DT_STRTAB/DT_SYMTAB。
fn looks_like_complete_dynamic(bytes: &[u8], offset: u64, size: u64) -> bool {
    let Some(end) = offset.checked_add(size) else {
        return false;
    };
    if end > bytes.len() as u64 {
        return false;
    }
    let mut has_strtab = false;
    let mut has_symtab = false;
    let mut terminated = false;
    let count = size as usize / 16;
    for i in 0..count {
        let base = offset as usize + i * 16;
        let Some(tag) = read_u64_le(bytes, base) else {
            return false;
        };
        let Some(val) = read_u64_le(bytes, base + 8) else {
            return false;
        };
        if tag == 0 {
            terminated = true;
            break;
        }
        match tag {
            goblin::elf::dynamic::DT_STRTAB => {
                has_strtab = val < bytes.len() as u64;
            }
            goblin::elf::dynamic::DT_SYMTAB => {
                has_symtab = val < bytes.len() as u64;
            }
            _ => {}
        }
    }
    terminated && has_strtab && has_symtab
}

#[inline]
fn read_u16_le(bytes: &[u8], offset: usize) -> Option<u16> {
    Some(u16::from_le_bytes(bytes.get(offset..offset + 2)?.try_into().ok()?))
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(offset..offset + 4)?.try_into().ok()?))
}

#[inline]
fn read_u64_le(bytes: &[u8], offset: usize) -> Option<u64> {
    Some(u64::from_le_bytes(bytes.get(offset..offset + 8)?.try_into().ok()?))
}

#[inline]
fn write_u16_le(bytes: &mut [u8], offset: usize, value: u16) {
    if let Some(dst) = bytes.get_mut(offset..offset + 2) {
        dst.copy_from_slice(&value.to_le_bytes());
    }
}

#[inline]
fn write_u64_le(bytes: &mut [u8], offset: usize, value: u64) {
    if let Some(dst) = bytes.get_mut(offset..offset + 8) {
        dst.copy_from_slice(&value.to_le_bytes());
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
        let prepared = prepare_elf_bytes(bytes);
        let elf = Elf::parse(&prepared)?;

        // 1. 校验架构与位宽：必须为 64-bit AArch64 ELF
        if !elf.is_64 || elf.header.e_machine != EM_AARCH64 {
            return Err(EmuError::InvalidElf(format!(
                "仅支持 64 位 AArch64 ELF (is_64={}, e_machine={})",
                elf.is_64, elf.header.e_machine
            )));
        }

        // 2. 遍历并映射所有 PT_LOAD 段
        let vma_label = format!("/data/local/tmp/{name}");
        let max_vaddr = map_pt_load_segments(uc, mem, &elf, &prepared, base_addr, &vma_label)?;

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
