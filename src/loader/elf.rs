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
const SHN_XINDEX: u16 = 0xffff;

#[derive(Clone, Copy)]
struct DynamicRepair {
    ph_index: usize,
    old_offset: u64,
    new_offset: u64,
    old_filesz: u64,
    new_filesz: u64,
    dynamic_vaddr: u64,
}

#[derive(Default)]
struct ElfRepairPlan {
    /// 需要写入 `e_shstrndx` 的新值。
    shstrndx: Option<u16>,
    /// 需要丢弃 section header 表（把 `e_shoff` / `e_shnum` / `e_shstrndx` 清零）。
    drop_section_table: bool,
    /// `PT_DYNAMIC` 修复信息。
    dynamic: Option<DynamicRepair>,
}

impl ElfRepairPlan {
    fn has_repairs(&self) -> bool {
        self.shstrndx.is_some() || self.drop_section_table || self.dynamic.is_some()
    }
}

#[derive(Clone, Copy)]
struct LoadSegment {
    offset: u64,
    vaddr: u64,
    filesz: u64,
    memsz: u64,
}

/// 返回仅供 `goblin::elf::Elf::parse` 使用的修复后 ELF 字节视图；合法 ELF 走 `Cow::Borrowed` 零拷贝。
///
/// 注意：调用方应始终使用**原始未修改字节**执行 `PT_LOAD` 内存映射或 `.rodata` 提取，
/// 确保 Guest 内存中 `base_addr + 0` 的 ELF Header / PHDR 与原始文件 100% 一致（避免触发加壳模块自校验失败）。
pub(crate) fn prepare_elf_bytes(bytes: &[u8]) -> Cow<'_, [u8]> {
    let plan = analyze_elf_repairs(bytes);
    if !plan.has_repairs() {
        return Cow::Borrowed(bytes);
    }
    let mut owned = bytes.to_vec();
    apply_elf_repairs(&mut owned, &plan);
    Cow::Owned(owned)
}

/// 针对加壳 / 内存转储工具产出的“可加载但元数据损坏”的 ELF 做保守原地修复（仅建议用于临时解析副本）。
#[cfg(test)]
pub(crate) fn repair_elf_metadata(bytes: &mut [u8]) -> bool {
    let plan = analyze_elf_repairs(bytes);
    if !plan.has_repairs() {
        return false;
    }
    apply_elf_repairs(bytes, &plan);
    true
}

fn apply_elf_repairs(bytes: &mut [u8], plan: &ElfRepairPlan) {
    if plan.drop_section_table {
        tracing::warn!(
            target: "runidbg::loader",
            "检测到损坏或越界的 ELF Section Header 表，解析副本已清空 e_shoff/e_shnum/e_shstrndx"
        );
        write_u64_le(bytes, 0x28, 0);
        write_u16_le(bytes, 0x3c, 0);
        write_u16_le(bytes, 0x3e, 0);
    } else if let Some(idx) = plan.shstrndx {
        let old_idx = read_u16_le(bytes, 0x3e).unwrap_or(0);
        tracing::warn!(
            target: "runidbg::loader",
            old_shstrndx = old_idx,
            new_shstrndx = idx,
            "检测到非法 e_shstrndx（如指向 SHT_NOBITS 或越界节），解析副本已自动修复"
        );
        write_u16_le(bytes, 0x3e, idx);
    }

    if let Some(dyn_rep) = plan.dynamic {
        tracing::warn!(
            target: "runidbg::loader",
            old_offset = format_args!("{:#x}", dyn_rep.old_offset),
            new_offset = format_args!("{:#x}", dyn_rep.new_offset),
            old_filesz = format_args!("{:#x}", dyn_rep.old_filesz),
            new_filesz = format_args!("{:#x}", dyn_rep.new_filesz),
            vaddr = format_args!("{:#x}", dyn_rep.dynamic_vaddr),
            "检测到 PT_DYNAMIC.p_offset 指向残缺副本，已按 p_vaddr 经 PT_LOAD 重定位解析偏移"
        );
        if let Some(ph_base) = read_u64_le(bytes, 0x20)
            .and_then(|v| usize::try_from(v).ok())
            .and_then(|phoff| {
                dyn_rep
                    .ph_index
                    .checked_mul(ELF64_PHDR_SIZE)
                    .and_then(|delta| phoff.checked_add(delta))
            })
        {
            if let Some(off_field) = ph_base.checked_add(8) {
                write_u64_le(bytes, off_field, dyn_rep.new_offset);
            }
            if dyn_rep.new_filesz != dyn_rep.old_filesz {
                if let Some(sz_field) = ph_base.checked_add(0x20) {
                    write_u64_le(bytes, sz_field, dyn_rep.new_filesz);
                }
            }
        }
        // 若节表仍保留，同步 `.dynamic` section header，避免按 section 读取时仍指向残缺副本。
        if let (Some(shoff), Some(shnum), Some(shentsize)) = (
            read_u64_le(bytes, 0x28).and_then(|v| usize::try_from(v).ok()),
            read_u16_le(bytes, 0x3c),
            read_u16_le(bytes, 0x3a),
        ) {
            if shoff > 0 && shnum > 0 && usize::from(shentsize) == ELF64_SHDR_SIZE {
                for i in 0..usize::from(shnum) {
                    let Some(base) = i
                        .checked_mul(ELF64_SHDR_SIZE)
                        .and_then(|d| shoff.checked_add(d))
                    else {
                        break;
                    };
                    let is_dyn = base
                        .checked_add(4)
                        .and_then(|o| read_u32_le(bytes, o))
                        == Some(SHT_DYNAMIC);
                    if !is_dyn {
                        continue;
                    }
                    let sh_addr = base.checked_add(0x10).and_then(|o| read_u64_le(bytes, o));
                    let sh_off = base.checked_add(0x18).and_then(|o| read_u64_le(bytes, o));
                    if sh_off == Some(dyn_rep.old_offset) || sh_addr == Some(dyn_rep.dynamic_vaddr)
                    {
                        if let Some(addr_f) = base.checked_add(0x10) {
                            write_u64_le(bytes, addr_f, dyn_rep.dynamic_vaddr);
                        }
                        if let Some(off_f) = base.checked_add(0x18) {
                            write_u64_le(bytes, off_f, dyn_rep.new_offset);
                        }
                        if dyn_rep.new_filesz != dyn_rep.old_filesz {
                            if let Some(sz_f) = base.checked_add(0x20) {
                                write_u64_le(bytes, sz_f, dyn_rep.new_filesz);
                            }
                        }
                    }
                }
            }
        }
    }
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
    if usize::from(shentsize) != ELF64_SHDR_SIZE {
        return true;
    }
    let Some(table_sz) = u64::from(shnum).checked_mul(ELF64_SHDR_SIZE as u64) else {
        return true;
    };
    let Some(table_end) = shoff.checked_add(table_sz) else {
        return true;
    };
    shoff == 0 || table_end > bytes.len() as u64
}

/// 若 `e_shstrndx` 指向的 section 不是合法 `SHT_STRTAB`，优先寻找真正的 `.shstrtab`（避开被 `sh_link` 引用的 `.dynstr`/`.strtab`）；
/// 找不到时改为 `0` (`SHN_UNDEF`)，避免将 `.dynstr` 错绑为节名表。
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
    // 兼容 ELF64 扩展节名表索引 SHN_XINDEX（真实索引在 shdr[0].sh_link）
    if shstrndx == SHN_XINDEX {
        let link = usize::try_from(shoff)
            .ok()
            .and_then(|o| o.checked_add(0x28))
            .and_then(|o| read_u32_le(bytes, o));
        if let Some(real_idx) = link.and_then(|l| u16::try_from(l).ok()) {
            if real_idx < shnum && is_valid_strtab_section(bytes, shoff, shnum, real_idx) {
                return None;
            }
        }
    } else if shstrndx < shnum && is_valid_strtab_section(bytes, shoff, shnum, shstrndx) {
        return None;
    }

    // 收集被其他节（如 SHT_DYNAMIC / SHT_DYNSYM / SHT_SYMTAB）通过 sh_link 引用的字符串表，避免错选 .dynstr / .strtab
    let mut linked_strtabs = std::collections::HashSet::new();
    if let Ok(shoff_usize) = usize::try_from(shoff) {
        for i in 1..usize::from(shnum) {
            let Some(base) = i
                .checked_mul(ELF64_SHDR_SIZE)
                .and_then(|d| shoff_usize.checked_add(d))
            else {
                break;
            };
            if let Some(link) = base.checked_add(0x28).and_then(|o| read_u32_le(bytes, o)) {
                if link > 0 && link < u32::from(shnum) {
                    linked_strtabs.insert(link as u16);
                }
            }
        }
    }

    // 逆序扫描（.shstrtab 通常位于节表末尾），仅采纳未被 sh_link 占用且包含典型节名标记的 SHT_STRTAB
    for idx in (1..shnum).rev() {
        if linked_strtabs.contains(&idx) {
            continue;
        }
        if let Some(slice) = valid_strtab_slice(bytes, shoff, shnum, idx) {
            if slice.windows(10).any(|w| w == b".shstrtab\0")
                || slice.windows(6).any(|w| w == b".text\0")
                || slice.windows(9).any(|w| w == b".dynamic\0")
                || slice.windows(8).any(|w| w == b".rodata\0")
            {
                return Some(idx);
            }
        }
    }
    Some(0)
}

fn valid_strtab_slice(bytes: &[u8], shoff: u64, shnum: u16, index: u16) -> Option<&[u8]> {
    if index >= shnum {
        return None;
    }
    let shoff_usize = usize::try_from(shoff).ok()?;
    let base = usize::from(index)
        .checked_mul(ELF64_SHDR_SIZE)
        .and_then(|d| shoff_usize.checked_add(d))?;
    if read_u32_le(bytes, base.checked_add(4)?) != Some(SHT_STRTAB) {
        return None;
    }
    let offset = read_u64_le(bytes, base.checked_add(0x18)?)?;
    let size = read_u64_le(bytes, base.checked_add(0x20)?)?;
    let end = offset.checked_add(size)?;
    let start_u = usize::try_from(offset).ok()?;
    let end_u = usize::try_from(end).ok()?;
    let slice = bytes.get(start_u..end_u)?;
    std::str::from_utf8(slice).ok()?;
    Some(slice)
}

fn is_valid_strtab_section(bytes: &[u8], shoff: u64, shnum: u16, index: u16) -> bool {
    valid_strtab_slice(bytes, shoff, shnum, index).is_some()
}

/// 将 ELF 虚拟地址经 `PT_LOAD` 表映射为文件偏移（用于校验 `DT_STRTAB` / `DT_SYMTAB` 等 `d_ptr` 字段）。
fn vaddr_to_file_offset(loads: &[LoadSegment], bytes_len: u64, vaddr: u64) -> Option<u64> {
    if vaddr == 0 {
        return None;
    }
    for load in loads {
        let backed = load.filesz.min(load.memsz);
        if backed == 0 || vaddr < load.vaddr {
            continue;
        }
        let delta = vaddr - load.vaddr;
        if delta >= backed {
            continue;
        }
        if let Some(off) = load.offset.checked_add(delta) {
            if off < bytes_len {
                return Some(off);
            }
        }
    }
    None
}

/// 检测 `PT_DYNAMIC.p_offset` 是否指向残缺副本，并计算由 `p_vaddr` 经 `PT_LOAD` 映射出的真实偏移与长度。
fn analyze_dynamic(bytes: &[u8]) -> Option<DynamicRepair> {
    let phoff = read_u64_le(bytes, 0x20)?;
    let phentsize = read_u16_le(bytes, 0x36)?;
    let phnum = read_u16_le(bytes, 0x38)?;
    if phnum == 0 || usize::from(phentsize) != ELF64_PHDR_SIZE {
        return None;
    }
    let table_sz = u64::from(phnum).checked_mul(ELF64_PHDR_SIZE as u64)?;
    let table_end = phoff.checked_add(table_sz)?;
    if phoff == 0 || table_end > bytes.len() as u64 {
        return None;
    }
    let phoff_usize = usize::try_from(phoff).ok()?;

    let mut loads = Vec::new();
    let mut dynamic: Option<(usize, u64, u64, u64, u64)> = None;
    for i in 0..usize::from(phnum) {
        let base = i
            .checked_mul(ELF64_PHDR_SIZE)
            .and_then(|d| phoff_usize.checked_add(d))?;
        let p_type = read_u32_le(bytes, base)?;
        let p_offset = read_u64_le(bytes, base.checked_add(8)?)?;
        let p_vaddr = read_u64_le(bytes, base.checked_add(0x10)?)?;
        let p_filesz = read_u64_le(bytes, base.checked_add(0x20)?)?;
        let p_memsz = read_u64_le(bytes, base.checked_add(0x28)?)?;
        if p_type == PT_LOAD && p_memsz > 0 {
            loads.push(LoadSegment {
                offset: p_offset,
                vaddr: p_vaddr,
                filesz: p_filesz,
                memsz: p_memsz,
            });
        } else if p_type == goblin::elf::program_header::PT_DYNAMIC {
            dynamic = Some((i, p_offset, p_vaddr, p_filesz, p_memsz));
        }
    }
    let (ph_index, current_offset, dynamic_vaddr, current_filesz, current_memsz) = dynamic?;
    if current_filesz >= 16
        && looks_like_complete_dynamic(bytes, &loads, current_offset, current_filesz).is_some()
    {
        return None;
    }

    let bytes_len = bytes.len() as u64;
    for load in &loads {
        let backed = load.filesz.min(load.memsz);
        if backed == 0 || dynamic_vaddr < load.vaddr {
            continue;
        }
        let delta = dynamic_vaddr - load.vaddr;
        if delta >= backed {
            continue;
        }
        let Some(candidate) = load.offset.checked_add(delta) else {
            continue;
        };
        if candidate >= bytes_len {
            continue;
        }
        let avail = (backed - delta).min(bytes_len - candidate);
        if avail < 16 {
            continue;
        }
        // 先按原 p_filesz 校验（不改变表尺寸）；若原 p_filesz 被截断或为 0，则退回到 p_memsz / 段剩余空间扫描到 DT_NULL
        let found_sz = if current_filesz >= 16
            && current_filesz <= avail
            && looks_like_complete_dynamic(bytes, &loads, candidate, current_filesz).is_some()
        {
            Some(current_filesz)
        } else {
            let max_scan = if current_memsz >= 16 && current_memsz <= avail {
                current_memsz
            } else {
                avail.min(64 * 1024)
            };
            looks_like_complete_dynamic(bytes, &loads, candidate, max_scan)
        };
        if let Some(new_filesz) = found_sz {
            if candidate == current_offset && new_filesz == current_filesz {
                continue;
            }
            return Some(DynamicRepair {
                ph_index,
                old_offset: current_offset,
                new_offset: candidate,
                old_filesz: current_filesz,
                new_filesz,
                dynamic_vaddr,
            });
        }
    }
    None
}

/// 判断给定文件偏移处是否是一份“完整”的 dynamic 表：以 `DT_NULL` 结束，且 `DT_STRTAB`/`DT_SYMTAB` 均有效映射于 `PT_LOAD` 内。
/// 若合法，返回截至 `DT_NULL`（含）的字节长度。
fn looks_like_complete_dynamic(
    bytes: &[u8],
    loads: &[LoadSegment],
    offset: u64,
    size: u64,
) -> Option<u64> {
    if size < 16 {
        return None;
    }
    let bytes_len = bytes.len() as u64;
    let end = offset.checked_add(size)?;
    if end > bytes_len {
        return None;
    }
    let off_usize = usize::try_from(offset).ok()?;
    let count = usize::try_from(size / 16).ok()?;
    let mut has_strtab = false;
    let mut has_symtab = false;
    let mut used_bytes: Option<u64> = None;
    for i in 0..count {
        let base = i.checked_mul(16).and_then(|d| off_usize.checked_add(d))?;
        let tag = read_u64_le(bytes, base)?;
        let val = read_u64_le(bytes, base.checked_add(8)?)?;
        if tag == 0 {
            used_bytes = Some(((i + 1) as u64).saturating_mul(16));
            break;
        }
        match tag {
            goblin::elf::dynamic::DT_STRTAB => {
                has_strtab = vaddr_to_file_offset(loads, bytes_len, val).is_some();
            }
            goblin::elf::dynamic::DT_SYMTAB => {
                has_symtab = vaddr_to_file_offset(loads, bytes_len, val).is_some();
            }
            _ => {}
        }
    }
    if has_strtab && has_symtab {
        used_bytes
    } else {
        None
    }
}

#[inline]
fn read_u16_le(bytes: &[u8], offset: usize) -> Option<u16> {
    let end = offset.checked_add(2)?;
    Some(u16::from_le_bytes(bytes.get(offset..end)?.try_into().ok()?))
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    Some(u32::from_le_bytes(bytes.get(offset..end)?.try_into().ok()?))
}

#[inline]
fn read_u64_le(bytes: &[u8], offset: usize) -> Option<u64> {
    let end = offset.checked_add(8)?;
    Some(u64::from_le_bytes(bytes.get(offset..end)?.try_into().ok()?))
}

#[inline]
fn write_u16_le(bytes: &mut [u8], offset: usize, value: u16) {
    if let Some(end) = offset.checked_add(2) {
        if let Some(dst) = bytes.get_mut(offset..end) {
            dst.copy_from_slice(&value.to_le_bytes());
        }
    }
}

#[inline]
fn write_u64_le(bytes: &mut [u8], offset: usize, value: u64) {
    if let Some(end) = offset.checked_add(8) {
        if let Some(dst) = bytes.get_mut(offset..end) {
            dst.copy_from_slice(&value.to_le_bytes());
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
        let prepared = prepare_elf_bytes(bytes);
        let elf = Elf::parse(&prepared)?;

        // 1. 校验架构与位宽：必须为 64-bit AArch64 ELF
        if !elf.is_64 || elf.header.e_machine != EM_AARCH64 {
            return Err(EmuError::InvalidElf(format!(
                "仅支持 64 位 AArch64 ELF (is_64={}, e_machine={})",
                elf.is_64, elf.header.e_machine
            )));
        }

        // 2. 遍历并映射所有 PT_LOAD 段（始终写入原始未修补 bytes，保持 Guest 内存中的 ELF Header / PHDR 原样）
        let vma_label = format!("/data/local/tmp/{name}");
        let max_vaddr = map_pt_load_segments(uc, mem, &elf, bytes, base_addr, &vma_label)?;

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
    use goblin::elf::dynamic::{DT_HASH, DT_NEEDED, DT_STRSZ, DT_STRTAB, DT_SYMENT, DT_SYMTAB};
    use goblin::elf::program_header::PT_DYNAMIC;
    use goblin::elf::section_header::SHT_NOBITS;

    fn put_u16(buf: &mut [u8], off: usize, v: u16) {
        buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
    }
    fn put_u32(buf: &mut [u8], off: usize, v: u32) {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn put_u64(buf: &mut [u8], off: usize, v: u64) {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }

    /// 构造一个带高虚拟地址段（p_vaddr > bytes.len()）、`.dynstr`、`.dynsym`、`.dynamic` 与可选 `.shstrtab` 的最小 AArch64 ELF64
    fn build_synthetic_elf(include_real_shstrtab: bool) -> Vec<u8> {
        let mut buf = vec![0u8; 0x1000];
        // ELF64 Header (0x00..0x40)
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2; // ELFCLASS64
        buf[5] = 1; // ELFDATA2LSB
        buf[6] = 1; // EV_CURRENT
        put_u16(&mut buf, 0x10, 3); // ET_DYN
        put_u16(&mut buf, 0x12, EM_AARCH64);
        put_u32(&mut buf, 0x14, 1);
        put_u64(&mut buf, 0x20, 0x40); // e_phoff
        put_u16(&mut buf, 0x34, ELF64_EHDR_SIZE as u16);
        put_u16(&mut buf, 0x36, ELF64_PHDR_SIZE as u16);
        put_u16(&mut buf, 0x38, 3); // 2x PT_LOAD + 1x PT_DYNAMIC
        put_u16(&mut buf, 0x3a, ELF64_SHDR_SIZE as u16);

        // 放一段非 UTF-8 字节，确保若把整文件当字符串表会稳定触发 goblin invalid utf8
        buf[0x1f0..0x1f8].copy_from_slice(&[0xff, 0xfe, 0x80, 0xc0, 0xff, 0xfe, 0x80, 0xc0]);

        // PT_LOAD[0]: off=0x000, vaddr=0x000, filesz=0x500, memsz=0x500 (PF_R | PF_X)
        let ph0 = 0x40;
        put_u32(&mut buf, ph0, PT_LOAD);
        put_u32(&mut buf, ph0 + 4, PF_R | PF_X);
        put_u64(&mut buf, ph0 + 8, 0);
        put_u64(&mut buf, ph0 + 0x10, 0);
        put_u64(&mut buf, ph0 + 0x18, 0);
        put_u64(&mut buf, ph0 + 0x20, 0x500);
        put_u64(&mut buf, ph0 + 0x28, 0x500);
        put_u64(&mut buf, ph0 + 0x30, 0x1000);

        // PT_LOAD[1]: off=0x500, vaddr=0x10500 (> bytes.len()!), filesz=0x300, memsz=0x300 (PF_R | PF_W)
        let ph1 = ph0 + ELF64_PHDR_SIZE;
        put_u32(&mut buf, ph1, PT_LOAD);
        put_u32(&mut buf, ph1 + 4, PF_R | PF_W);
        put_u64(&mut buf, ph1 + 8, 0x500);
        put_u64(&mut buf, ph1 + 0x10, 0x1_0500);
        put_u64(&mut buf, ph1 + 0x18, 0x1_0500);
        put_u64(&mut buf, ph1 + 0x20, 0x300);
        put_u64(&mut buf, ph1 + 0x28, 0x300);
        put_u64(&mut buf, ph1 + 0x30, 0x1000);

        // .dynsym 放在 PT_LOAD[1] 内 off=0x500 -> vaddr=0x10500（位于 .dynstr 之前，供 goblin 无 DT_HASH 时推断符号数）
        let dynsym_off = 0x500usize;
        let dynsym_vaddr = 0x1_0500u64;
        // sym[1] ("foo_sym", st_value=0x200)
        put_u32(&mut buf, dynsym_off + 24, 9); // st_name = "foo_sym"
        buf[dynsym_off + 24 + 4] = 0x12; // STB_GLOBAL | STT_FUNC
        put_u16(&mut buf, dynsym_off + 24 + 6, 1);
        put_u64(&mut buf, dynsym_off + 24 + 8, 0x200);
        put_u64(&mut buf, dynsym_off + 24 + 16, 4);

        // .dynstr 放在 PT_LOAD[1] 内 off=0x540 -> vaddr=0x10540 (> bytes.len()!)
        let dynstr_off = 0x540usize;
        let dynstr_vaddr = 0x1_0540u64;
        let dynstr_bytes = b"\0libc.so\0foo_sym\0";
        buf[dynstr_off..dynstr_off + dynstr_bytes.len()].copy_from_slice(dynstr_bytes);

        // SysV DT_HASH (nbucket=1, nchain=2) 放在 PT_LOAD[1] 内 off=0x580 -> vaddr=0x10580
        let hash_off = 0x580usize;
        let hash_vaddr = 0x1_0580u64;
        put_u32(&mut buf, hash_off, 1); // nbucket
        put_u32(&mut buf, hash_off + 4, 2); // nchain (2 syms: undef + foo_sym)

        // 真实 dynamic 表放在 PT_LOAD[1] 内 off=0x600 -> vaddr=0x10600 (7 * 16 = 0x70 字节)
        let real_dyn_off = 0x600usize;
        let real_dyn_vaddr = 0x1_0600u64;
        let entries: [(u64, u64); 7] = [
            (DT_NEEDED, 1), // "libc.so"
            (DT_HASH, hash_vaddr),
            (DT_STRTAB, dynstr_vaddr),
            (DT_SYMTAB, dynsym_vaddr),
            (DT_STRSZ, dynstr_bytes.len() as u64),
            (DT_SYMENT, 24),
            (0, 0),
        ];
        for (i, (t, v)) in entries.iter().enumerate() {
            put_u64(&mut buf, real_dyn_off + i * 16, *t);
            put_u64(&mut buf, real_dyn_off + i * 16 + 8, *v);
        }

        // PT_DYNAMIC 默认指向真实 dynamic 表
        let ph2 = ph1 + ELF64_PHDR_SIZE;
        put_u32(&mut buf, ph2, PT_DYNAMIC);
        put_u32(&mut buf, ph2 + 4, PF_R | PF_W);
        put_u64(&mut buf, ph2 + 8, real_dyn_off as u64);
        put_u64(&mut buf, ph2 + 0x10, real_dyn_vaddr);
        put_u64(&mut buf, ph2 + 0x18, real_dyn_vaddr);
        put_u64(&mut buf, ph2 + 0x20, 0x70);
        put_u64(&mut buf, ph2 + 0x28, 0x70);
        put_u64(&mut buf, ph2 + 0x30, 8);

        // 可选真实 .shstrtab 放在 off=0x800
        let shstr_off = 0x800usize;
        let shstr_bytes = b"\0.dynstr\0.dynamic\0.shstrtab\0";
        if include_real_shstrtab {
            buf[shstr_off..shstr_off + shstr_bytes.len()].copy_from_slice(shstr_bytes);
        }

        // Section Header Table 放在 off=0x900
        let shoff = 0x900usize;
        let shnum: u16 = if include_real_shstrtab { 5 } else { 4 };
        put_u64(&mut buf, 0x28, shoff as u64);
        put_u16(&mut buf, 0x3c, shnum);
        put_u16(&mut buf, 0x3e, if include_real_shstrtab { 4 } else { 0 });

        // sh[1]: SHT_NOBITS 覆盖整文件（模拟 dump 工具伪造节）
        let sh1 = shoff + ELF64_SHDR_SIZE;
        let total_len = buf.len() as u64;
        put_u32(&mut buf, sh1 + 4, SHT_NOBITS);
        put_u64(&mut buf, sh1 + 0x18, 0);
        put_u64(&mut buf, sh1 + 0x20, total_len);

        // sh[2]: .dynstr (SHT_STRTAB, 被 sh[3].sh_link 引用)
        let sh2 = shoff + 2 * ELF64_SHDR_SIZE;
        put_u32(&mut buf, sh2, 1); // ".dynstr"
        put_u32(&mut buf, sh2 + 4, SHT_STRTAB);
        put_u64(&mut buf, sh2 + 0x10, dynstr_vaddr);
        put_u64(&mut buf, sh2 + 0x18, dynstr_off as u64);
        put_u64(&mut buf, sh2 + 0x20, dynstr_bytes.len() as u64);

        // sh[3]: .dynamic (SHT_DYNAMIC, sh_link = 2)
        let sh3 = shoff + 3 * ELF64_SHDR_SIZE;
        put_u32(&mut buf, sh3, 9); // ".dynamic"
        put_u32(&mut buf, sh3 + 4, SHT_DYNAMIC);
        put_u64(&mut buf, sh3 + 0x10, real_dyn_vaddr);
        put_u64(&mut buf, sh3 + 0x18, real_dyn_off as u64);
        put_u64(&mut buf, sh3 + 0x20, 0x70);
        put_u32(&mut buf, sh3 + 0x28, 2); // sh_link -> .dynstr

        if include_real_shstrtab {
            let sh4 = shoff + 4 * ELF64_SHDR_SIZE;
            put_u32(&mut buf, sh4, 18); // ".shstrtab"
            put_u32(&mut buf, sh4 + 4, SHT_STRTAB);
            put_u64(&mut buf, sh4 + 0x18, shstr_off as u64);
            put_u64(&mut buf, sh4 + 0x20, shstr_bytes.len() as u64);
        }

        buf
    }

    #[test]
    fn test_prepare_elf_bytes_clean_high_vaddr_is_zero_copy() {
        let valid = build_synthetic_elf(true);
        let prepared = prepare_elf_bytes(&valid);
        assert!(
            matches!(prepared, Cow::Borrowed(_)),
            "合法 ELF（含 p_vaddr > bytes.len() 的 DT_STRTAB/DT_SYMTAB）应走 Cow::Borrowed 零拷贝"
        );
        let elf = Elf::parse(&prepared).expect("clean synthetic ELF should parse");
        assert_eq!(elf.libraries, vec!["libc.so"]);
    }

    #[test]
    fn test_repair_shstrndx_nobits_prefers_real_shstrtab_and_never_hijacks_dynstr() {
        // Case A: 无真实 .shstrtab，仅存在被 sh_link 引用的 .dynstr -> 应置 0 (SHN_UNDEF)，绝不错绑 .dynstr
        let mut elf_no_shstr = build_synthetic_elf(false);
        put_u16(&mut elf_no_shstr, 0x3e, 1); // 指向 sh[1] (SHT_NOBITS 覆盖整文件)
        assert!(Elf::parse(&elf_no_shstr).is_err());
        let prepared = prepare_elf_bytes(&elf_no_shstr);
        assert!(matches!(prepared, Cow::Owned(_)));
        assert_eq!(read_u16_le(&prepared, 0x3e), Some(0));
        let parsed = Elf::parse(&prepared).expect("repaired ELF should parse");
        assert_eq!(parsed.libraries, vec!["libc.so"]);

        // Case B: 存在真实 .shstrtab (sh[4]) 但 e_shstrndx 被改坏为 1 -> 应恢复到 sh[4] 而非 sh[2] (.dynstr)
        let mut elf_with_shstr = build_synthetic_elf(true);
        put_u16(&mut elf_with_shstr, 0x3e, 1);
        let prepared2 = prepare_elf_bytes(&elf_with_shstr);
        assert_eq!(read_u16_le(&prepared2, 0x3e), Some(4));
        let parsed2 = Elf::parse(&prepared2).expect("repaired ELF with real shstrtab should parse");
        assert_eq!(parsed2.header.e_shstrndx, 4);

        // Case C: 越界 e_shstrndx >= e_shnum -> 不得越界读任意文件数据，应安全修复
        let mut elf_oob = build_synthetic_elf(false);
        put_u16(&mut elf_oob, 0x3e, 99);
        let prepared3 = prepare_elf_bytes(&elf_oob);
        assert_eq!(read_u16_le(&prepared3, 0x3e), Some(0));

        // Case D: 合法 SHN_XINDEX (0xFFFF) + sh[0].sh_link = 4 -> 保持零拷贝不动
        let mut elf_xindex = build_synthetic_elf(true);
        put_u16(&mut elf_xindex, 0x3e, SHN_XINDEX);
        put_u32(&mut elf_xindex, 0x900 + 0x28, 4);
        assert!(matches!(prepare_elf_bytes(&elf_xindex), Cow::Borrowed(_)));
    }

    #[test]
    fn test_repair_truncated_dynamic_and_drop_corrupt_section_table() {
        let mut buf = build_synthetic_elf(false);
        // 在文件尾 0xd00 放一份仅含 DT_NEEDED + DT_NULL 的残缺 dynamic 副本（同时把 p_filesz 截短到 0x20）
        let fake_dyn_off = 0xd00usize;
        put_u64(&mut buf, fake_dyn_off, DT_NEEDED);
        put_u64(&mut buf, fake_dyn_off + 8, 1);
        put_u64(&mut buf, fake_dyn_off + 16, 0);
        put_u64(&mut buf, fake_dyn_off + 24, 0);

        let ph2 = 0x40 + 2 * ELF64_PHDR_SIZE;
        put_u64(&mut buf, ph2 + 8, fake_dyn_off as u64); // 篡改 PT_DYNAMIC.p_offset
        put_u64(&mut buf, ph2 + 0x20, 0x20); // 截短 PT_DYNAMIC.p_filesz
        let sh3 = 0x900 + 3 * ELF64_SHDR_SIZE;
        put_u64(&mut buf, sh3 + 0x18, fake_dyn_off as u64);
        put_u64(&mut buf, sh3 + 0x20, 0x20);

        // 同时把 e_shstrndx 改为 NOBITS 节 1
        put_u16(&mut buf, 0x3e, 1);

        let prepared = prepare_elf_bytes(&buf);
        assert_eq!(read_u64_le(&prepared, ph2 + 8), Some(0x600));
        assert_eq!(read_u64_le(&prepared, ph2 + 0x20), Some(0x70));
        assert_eq!(read_u64_le(&prepared, sh3 + 0x18), Some(0x600));
        assert_eq!(read_u64_le(&prepared, sh3 + 0x20), Some(0x70));
        let elf = Elf::parse(&prepared).expect("repaired dynamic ELF should parse");
        assert_eq!(elf.libraries, vec!["libc.so"]);
        assert!(elf.dynsyms.len() >= 2);

        // 节头表越界时清空 e_shoff/e_shnum/e_shstrndx
        let mut corrupt_sh = build_synthetic_elf(false);
        put_u64(&mut corrupt_sh, 0x28, 0xffff_ff00);
        assert!(repair_elf_metadata(&mut corrupt_sh));
        assert_eq!(read_u64_le(&corrupt_sh, 0x28), Some(0));
        assert_eq!(read_u16_le(&corrupt_sh, 0x3c), Some(0));
        assert_eq!(read_u16_le(&corrupt_sh, 0x3e), Some(0));
    }

    #[test]
    fn test_real_dumped_samples_parse_and_preserve_guest_ehdr() {
        for sample in ["samples/libDexHelper.so", "samples/libxxsdk.so"] {
            if !Path::new(sample).exists() {
                continue;
            }
            let raw = fs::read(sample).expect("read sample");
            let prepared = prepare_elf_bytes(&raw);
            assert!(
                matches!(prepared, Cow::Owned(_)),
                "{sample} 应触发元数据修复"
            );
            // 不得把 .dynstr (sh[2]) 错绑成 e_shstrndx
            assert_eq!(
                read_u16_le(&prepared, 0x3e),
                Some(0),
                "{sample} 无真实 .shstrtab，应将 e_shstrndx 置 0 而非错绑 .dynstr"
            );
            let elf = Elf::parse(&prepared).expect("repaired sample ELF should parse");
            assert!(elf.dynamic.is_some());
            assert!(!elf.dynsyms.is_empty());
            assert!(!elf.libraries.is_empty());

            // 验证映射进 Guest 内存的 ELF Header 保持原始磁盘字节未被修改
            let mut emu = crate::emulator::AndroidEmulator::builder().build().unwrap();
            let loaded = emu
                .load_library_with_init(sample, false)
                .expect("load sample");
            let guest_ehdr = emu
                .uc()
                .mem_read_as_vec(loaded.base_addr, ELF64_EHDR_SIZE)
                .unwrap();
            assert_eq!(
                guest_ehdr.as_slice(),
                &raw[..ELF64_EHDR_SIZE],
                "{sample} 映射进 Guest 内存的 ELF Header 必须与原始文件字节 100% 一致"
            );
        }
    }
}
