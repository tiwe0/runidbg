use anyhow::Result;
use runidbg_arm64_emu_tracer::os::DeviceProfile;
use runidbg_arm64_emu_tracer::AndroidEmulator;

fn main() -> Result<()> {
    let so_path = "samples/shumei/libsmsdk.so";
    let helper_path = "samples/shumei/libDexHelper.so";
    let pkg_name = "com.mcdonalds.gma.cn";

    // 1. 构建 Android ARM64 模拟器
    let mut emu = AndroidEmulator::builder()
        .package_name(pkg_name)
        .device_profile(DeviceProfile::pixel_8_pro())
        .add_search_path("samples")
        .build()?;

    // 该样本由 DexHelper 壳保护，`libsmsdk.so` 的构造器会轮询
    // `/proc/self/maps` 中的 `DexHelper` 标记。实际 App 会先加载
    // `libDexHelper.so`，这里按同样顺序预加载壳模块。
    let helper = emu.load_library(helper_path)?;
    println!(
        "[+] 预加载壳模块: {} @ 0x{:016x} (size=0x{:x}, init_array={})",
        helper.name,
        helper.base_addr,
        helper.image_size,
        helper.init_array.len()
    );

    let module = emu.load_library(so_path)?;
    println!(
        "[+] 加载真实 clang AArch64 ELF: {} @ 0x{:016x} (size=0x{:x}, init_array={})",
        module.name,
        module.base_addr,
        module.image_size,
        module.init_array.len()
    );

    // 2. 引导执行 JNI_OnLoad
    let jni_ver = emu.call_jni_onload(&module)?.expect("应导出 JNI_OnLoad");
    println!("[+] JNI_OnLoad 返回 0x{jni_ver:08x}");
    for reg in &emu.jni().registered_natives {
        println!(
            "    [RegisterNatives] {}.{}{}=> 0x{:016x}",
            reg.class_name, reg.name, reg.sig, reg.fn_ptr
        );
    }

    Ok(())
}
