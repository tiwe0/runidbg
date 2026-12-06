use anyhow::Result;
use runidbg_arm64_emu_tracer::AndroidEmulator;

fn main() -> Result<()> {
    let helper_path = "samples/libDexHelper.so";
    let so_path = "samples/libxxsdk.so";
    let pkg_name = "com.demo.android.app";

    // 1. 构建 Android ARM64 模拟器
    let mut emu = AndroidEmulator::builder().package_name(pkg_name).build()?;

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
        "[+] 加载真实 so文件 ELF: {} @ 0x{:016x} (size=0x{:x}, init_array={})",
        module.name,
        module.base_addr,
        module.image_size,
        module.init_array.len()
    );

    // 2. 引导执行 JNI_OnLoad（动态注册 com/demo/CryptoSigner.sign）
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
