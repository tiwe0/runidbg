use std::collections::HashMap;

/// JNI 标准状态码与常量
pub const JNI_OK: i32 = 0;
pub const JNI_ERR: i32 = -1;
pub const JNI_VERSION_1_6: i32 = 0x0001_0006;
pub const JNI_FALSE: u64 = 0;
pub const JNI_TRUE: u64 = 1;
/// Release*ArrayElements 模式：只回写不释放缓冲
pub const JNI_COMMIT: i32 = 1;
/// Release*ArrayElements 模式：释放缓冲但不回写
pub const JNI_ABORT: i32 = 2;

/// 伪造 Java 对象句柄（jobject / jclass / jstring / jbyteArray）
/// 约定：0 代表 Java `null`，有效句柄从 `0x1000_0001` 递增分配，便于调试区分指针与句柄
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct JObjectRef(pub u64);

impl JObjectRef {
    pub const NULL: Self = Self(0);

    #[inline]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }
}

/// JNI 方法参数与返回值统一封装（对应 C 侧 `jvalue` union）
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum JValue {
    Void,
    Boolean(bool),
    Byte(i8),
    Char(u16),
    Short(i16),
    Int(i32),
    Long(i64),
    Float(f32),
    Double(f64),
    Object(JObjectRef),
}

impl JValue {
    /// 转换为 AAPCS64 通用寄存器 `X0` 编码值
    pub fn as_u64(&self) -> u64 {
        match *self {
            Self::Void => 0,
            Self::Boolean(b) => u64::from(b),
            Self::Byte(v) => v as i64 as u64,
            Self::Char(v) => u64::from(v),
            Self::Short(v) => v as i64 as u64,
            Self::Int(v) => v as i64 as u64,
            Self::Long(v) => v as u64,
            Self::Float(v) => u64::from(v.to_bits()),
            Self::Double(v) => v.to_bits(),
            Self::Object(r) => r.0,
        }
    }

    pub fn as_object(&self) -> Option<JObjectRef> {
        match *self {
            Self::Object(r) => Some(r),
            _ => None,
        }
    }

    pub fn as_int(&self) -> Option<i32> {
        match *self {
            Self::Int(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_long(&self) -> Option<i64> {
        match *self {
            Self::Long(v) => Some(v),
            Self::Int(v) => Some(i64::from(v)),
            _ => None,
        }
    }

    /// 宽松读取数值字段（兼容 JS `newObject`/`setField` 未显式指定签名时的数字写入；绝不把 `Object` 强转为原始值）
    pub fn as_boolean_coerced(&self) -> Option<bool> {
        match *self {
            Self::Boolean(b) => Some(b),
            Self::Byte(v) => Some(v != 0),
            Self::Char(v) => Some(v != 0),
            Self::Short(v) => Some(v != 0),
            Self::Int(v) => Some(v != 0),
            Self::Long(v) => Some(v != 0),
            _ => None,
        }
    }

    pub fn as_byte_coerced(&self) -> Option<i8> {
        match *self {
            Self::Byte(v) => Some(v),
            Self::Char(v) => Some(v as i8),
            Self::Short(v) => Some(v as i8),
            Self::Int(v) => Some(v as i8),
            Self::Long(v) => Some(v as i8),
            Self::Boolean(b) => Some(i8::from(b)),
            _ => None,
        }
    }

    pub fn as_char_coerced(&self) -> Option<u16> {
        match *self {
            Self::Char(v) => Some(v),
            Self::Byte(v) => Some(v as i16 as u16),
            Self::Short(v) => Some(v as u16),
            Self::Int(v) => Some(v as u16),
            Self::Long(v) => Some(v as u16),
            _ => None,
        }
    }

    pub fn as_short_coerced(&self) -> Option<i16> {
        match *self {
            Self::Short(v) => Some(v),
            Self::Byte(v) => Some(i16::from(v)),
            Self::Char(v) => Some(v as i16),
            Self::Int(v) => Some(v as i16),
            Self::Long(v) => Some(v as i16),
            _ => None,
        }
    }

    pub fn as_int_coerced(&self) -> Option<i32> {
        match *self {
            Self::Int(v) => Some(v),
            Self::Boolean(b) => Some(i32::from(b)),
            Self::Byte(v) => Some(i32::from(v)),
            Self::Char(v) => Some(i32::from(v)),
            Self::Short(v) => Some(i32::from(v)),
            Self::Long(v) => Some(v as i32),
            _ => None,
        }
    }

    pub fn as_long_coerced(&self) -> Option<i64> {
        match *self {
            Self::Long(v) => Some(v),
            Self::Int(v) => Some(i64::from(v)),
            Self::Short(v) => Some(i64::from(v)),
            Self::Char(v) => Some(i64::from(v)),
            Self::Byte(v) => Some(i64::from(v)),
            Self::Boolean(b) => Some(i64::from(b)),
            _ => None,
        }
    }

    pub fn as_float_coerced(&self) -> Option<f32> {
        match *self {
            Self::Float(v) => Some(v),
            Self::Double(v) => Some(v as f32),
            Self::Int(v) => Some(v as f32),
            Self::Long(v) => Some(v as f32),
            Self::Short(v) => Some(f32::from(v)),
            Self::Char(v) => Some(f32::from(v)),
            Self::Byte(v) => Some(f32::from(v)),
            _ => None,
        }
    }

    pub fn as_double_coerced(&self) -> Option<f64> {
        match *self {
            Self::Double(v) => Some(v),
            Self::Float(v) => Some(f64::from(v)),
            Self::Int(v) => Some(f64::from(v)),
            Self::Long(v) => Some(v as f64),
            Self::Short(v) => Some(f64::from(v)),
            Self::Char(v) => Some(f64::from(v)),
            Self::Byte(v) => Some(f64::from(v)),
            _ => None,
        }
    }

    /// 按位精确比较两个 `JValue`（避免 `-0.0 == +0.0` 丢失符号位与 `NaN != NaN` 引起伪差异）
    pub fn bitwise_eq(&self, other: &Self) -> bool {
        match (*self, *other) {
            (Self::Void, Self::Void) => true,
            (Self::Boolean(a), Self::Boolean(b)) => a == b,
            (Self::Byte(a), Self::Byte(b)) => a == b,
            (Self::Char(a), Self::Char(b)) => a == b,
            (Self::Short(a), Self::Short(b)) => a == b,
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Long(a), Self::Long(b)) => a == b,
            (Self::Float(a), Self::Float(b)) => a.to_bits() == b.to_bits(),
            (Self::Double(a), Self::Double(b)) => a.to_bits() == b.to_bits(),
            (Self::Object(a), Self::Object(b)) => a == b,
            _ => false,
        }
    }
}

/// 内置 Android/Java 常见对象模型
#[derive(Debug, Clone, PartialEq)]
pub enum JObject {
    /// `java/lang/String`
    String(String),
    /// `[Z` (`jbooleanArray`)
    BooleanArray(Vec<u8>),
    /// `[B` (`jbyteArray`)
    ByteArray(Vec<u8>),
    /// `[C` (`jcharArray`)
    CharArray(Vec<u16>),
    /// `[S` (`jshortArray`)
    ShortArray(Vec<i16>),
    /// `[I` (`jintArray`)
    IntArray(Vec<i32>),
    /// `[J` (`jlongArray`)
    LongArray(Vec<i64>),
    /// `[F` (`jfloatArray`)
    FloatArray(Vec<f32>),
    /// `[D` (`jdoubleArray`)
    DoubleArray(Vec<f64>),
    /// `java/nio/DirectByteBuffer`
    DirectBuffer { addr: u64, capacity: usize },
    /// `java/lang/reflect/Method`
    ReflectedMethod { method_id: u64 },
    /// `java/lang/reflect/Field`
    ReflectedField { field_id: u64 },
    /// `java/lang/Class` (`jclass`)
    Class { name: String },
    /// `android/content/Context`
    Context { package_name: String },
    /// `android/content/pm/PackageManager`
    PackageManager,
    /// `android/content/pm/PackageInfo`
    PackageInfo {
        package_name: String,
        version_name: String,
        version_code: i32,
    },
    /// `android/content/pm/Signature`
    Signature(Vec<u8>),
    /// `[Ljava/lang/Object;`
    ObjectArray(Vec<JObjectRef>),
    /// `java/lang/StringBuilder` / `java/lang/StringBuffer`（按 Java UTF-16 `u16` 码元存储，无损保留代理对与类名身份）
    StringBuilder {
        class_name: String,
        units: Vec<u16>,
    },
    /// `java/util/ArrayList` / `LinkedList` / `HashSet` / `List` / `Set`
    List {
        class_name: String,
        items: Vec<JObjectRef>,
    },
    /// `java/util/HashMap` / `LinkedHashMap` / `Map`
    Map {
        class_name: String,
        entries: Vec<(JObjectRef, JObjectRef)>,
    },
    /// `java/util/Iterator`
    Iterator {
        items: Vec<JObjectRef>,
        pos: usize,
    },
    /// 用户自定义对象模型，支持按字段名挂载任意 `JValue`
    Custom {
        class_name: String,
        fields: HashMap<String, JValue>,
    },
}

impl JObject {
    /// 返回对象对应的 JNI 内部类名（如 `java/lang/String`）
    pub fn class_name(&self) -> &str {
        match self {
            Self::String(_) => "java/lang/String",
            Self::BooleanArray(_) => "[Z",
            Self::ByteArray(_) => "[B",
            Self::CharArray(_) => "[C",
            Self::ShortArray(_) => "[S",
            Self::IntArray(_) => "[I",
            Self::LongArray(_) => "[J",
            Self::FloatArray(_) => "[F",
            Self::DoubleArray(_) => "[D",
            Self::DirectBuffer { .. } => "java/nio/DirectByteBuffer",
            Self::ReflectedMethod { .. } => "java/lang/reflect/Method",
            Self::ReflectedField { .. } => "java/lang/reflect/Field",
            Self::Class { name } => name.as_str(),
            Self::Context { .. } => "android/content/Context",
            Self::PackageManager => "android/content/pm/PackageManager",
            Self::PackageInfo { .. } => "android/content/pm/PackageInfo",
            Self::Signature(_) => "android/content/pm/Signature",
            Self::ObjectArray(_) => "[Ljava/lang/Object;",
            Self::StringBuilder { class_name, .. }
            | Self::List { class_name, .. }
            | Self::Map { class_name, .. } => class_name.as_str(),
            Self::Iterator { .. } => "java/util/Iterator",
            Self::Custom { class_name, .. } => class_name.as_str(),
        }
    }

    /// 返回数组长度（非数组对象返回 `None`）
    pub fn array_len(&self) -> Option<usize> {
        match self {
            Self::BooleanArray(v) | Self::ByteArray(v) => Some(v.len()),
            Self::CharArray(v) => Some(v.len()),
            Self::ShortArray(v) => Some(v.len()),
            Self::IntArray(v) => Some(v.len()),
            Self::LongArray(v) => Some(v.len()),
            Self::FloatArray(v) => Some(v.len()),
            Self::DoubleArray(v) => Some(v.len()),
            Self::ObjectArray(v) => Some(v.len()),
            _ => None,
        }
    }

    /// 返回基础类型数组的单个元素字节大小
    pub fn primitive_elem_size(&self) -> Option<usize> {
        match self {
            Self::BooleanArray(_) | Self::ByteArray(_) => Some(1),
            Self::CharArray(_) | Self::ShortArray(_) => Some(2),
            Self::IntArray(_) | Self::FloatArray(_) => Some(4),
            Self::LongArray(_) | Self::DoubleArray(_) => Some(8),
            _ => None,
        }
    }

    /// 校验对象是否匹配指定的基础数组槽位序号（0=Z, 1=B, 2=C, 3=S, 4=I, 5=J, 6=F, 7=D）
    pub fn matches_primitive_kind(&self, kind_idx: usize) -> bool {
        matches!(
            (self, kind_idx),
            (Self::BooleanArray(_), 0)
                | (Self::ByteArray(_), 1)
                | (Self::CharArray(_), 2)
                | (Self::ShortArray(_), 3)
                | (Self::IntArray(_), 4)
                | (Self::LongArray(_), 5)
                | (Self::FloatArray(_), 6)
                | (Self::DoubleArray(_), 7)
        )
    }

    /// 将任意基础类型数组序列化为小端字节数组（供 `Get*ArrayElements` / `Get*ArrayRegion` 共用）
    pub fn to_primitive_bytes(&self) -> Option<Vec<u8>> {
        match self {
            Self::BooleanArray(v) | Self::ByteArray(v) => Some(v.clone()),
            Self::CharArray(v) => Some(v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            Self::ShortArray(v) => Some(v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            Self::IntArray(v) => Some(v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            Self::LongArray(v) => Some(v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            Self::FloatArray(v) => Some(v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            Self::DoubleArray(v) => Some(v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            _ => None,
        }
    }

    /// 将小端字节切片回写到基础类型数组的指定元素偏移（供 `Release*ArrayElements` / `Set*ArrayRegion` 共用）
    pub fn write_primitive_bytes(&mut self, offset_elems: usize, bytes: &[u8]) -> bool {
        match self {
            Self::BooleanArray(v) | Self::ByteArray(v) => {
                let end = (offset_elems + bytes.len()).min(v.len());
                if offset_elems <= end {
                    v[offset_elems..end].copy_from_slice(&bytes[..end - offset_elems]);
                }
                true
            }
            Self::CharArray(v) => {
                for (i, chunk) in bytes.as_chunks::<2>().0.iter().enumerate() {
                    if let Some(slot) = v.get_mut(offset_elems + i) {
                        *slot = u16::from_le_bytes(*chunk);
                    }
                }
                true
            }
            Self::ShortArray(v) => {
                for (i, chunk) in bytes.as_chunks::<2>().0.iter().enumerate() {
                    if let Some(slot) = v.get_mut(offset_elems + i) {
                        *slot = i16::from_le_bytes(*chunk);
                    }
                }
                true
            }
            Self::IntArray(v) => {
                for (i, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
                    if let Some(slot) = v.get_mut(offset_elems + i) {
                        *slot = i32::from_le_bytes(*chunk);
                    }
                }
                true
            }
            Self::LongArray(v) => {
                for (i, chunk) in bytes.as_chunks::<8>().0.iter().enumerate() {
                    if let Some(slot) = v.get_mut(offset_elems + i) {
                        *slot = i64::from_le_bytes(*chunk);
                    }
                }
                true
            }
            Self::FloatArray(v) => {
                for (i, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
                    if let Some(slot) = v.get_mut(offset_elems + i) {
                        *slot = f32::from_le_bytes(*chunk);
                    }
                }
                true
            }
            Self::DoubleArray(v) => {
                for (i, chunk) in bytes.as_chunks::<8>().0.iter().enumerate() {
                    if let Some(slot) = v.get_mut(offset_elems + i) {
                        *slot = f64::from_le_bytes(*chunk);
                    }
                }
                true
            }
            _ => false,
        }
    }
}

/// `jmethodID` 元数据描述
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MethodDesc {
    pub class_name: String,
    pub name: String,
    pub sig: String,
    pub is_static: bool,
}

/// `jfieldID` 元数据描述
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldDesc {
    pub class_name: String,
    pub name: String,
    pub sig: String,
    pub is_static: bool,
}

/// 通过 `RegisterNatives` 动态注册的本地方法记录
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegisteredNative {
    pub class_name: String,
    pub name: String,
    pub sig: String,
    pub fn_ptr: u64,
}

/// JNI 对象引用表：统一管理 LocalRef（引用计数）与 GlobalRef（引用计数）生命周期
#[derive(Debug, Clone)]
pub struct ObjectTable {
    next_handle: u64,
    objects: HashMap<u64, JObject>,
    local_refs: HashMap<u64, usize>,
    global_refs: HashMap<u64, usize>,
    class_cache: HashMap<String, JObjectRef>,
    /// `PushLocalFrame` / `PopLocalFrame` 每帧局部引用账本（记录该帧内新建或 retain 的 `(handle, count)`）
    local_frames: Vec<HashMap<u64, usize>>,
    /// 保留通过 `NewObjectArray(len, elemClass, init)` 创建的对象数组精确类名（如 `[[C`、`[Ljava/lang/String;`）
    array_class_names: HashMap<u64, String>,
}

impl JObject {
    /// 按位精确比较两个 `JObject`（用于时间旅行增量 diff，避免 NaN 膨胀与 -0.0 漏检）
    pub fn bitwise_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::FloatArray(a), Self::FloatArray(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits())
            }
            (Self::DoubleArray(a), Self::DoubleArray(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits())
            }
            (
                Self::Custom {
                    class_name: ca,
                    fields: fa,
                },
                Self::Custom {
                    class_name: cb,
                    fields: fb,
                },
            ) => {
                ca == cb
                    && fa.len() == fb.len()
                    && fa
                        .iter()
                        .all(|(k, va)| fb.get(k).is_some_and(|vb| va.bitwise_eq(vb)))
            }
            _ => self == other,
        }
    }
}

impl Default for ObjectTable {
    fn default() -> Self {
        Self::new()
    }
}

impl ObjectTable {
    pub fn new() -> Self {
        Self {
            next_handle: 0x1000_0001,
            objects: HashMap::new(),
            local_refs: HashMap::new(),
            global_refs: HashMap::new(),
            class_cache: HashMap::new(),
            local_frames: Vec::new(),
            array_class_names: HashMap::new(),
        }
    }

    /// 返回下一个待分配的句柄 ID（供 JS 桥接区分回调前既有句柄与回调内新建句柄）
    pub fn next_handle(&self) -> u64 {
        self.next_handle
    }

    /// 压入一层 JNI 局部引用帧（与 `pop_local_frame` 配对，用于常驻 RPC 批量回收单次请求产生的临时 LocalRef）
    pub fn push_local_frame(&mut self) {
        self.local_frames.push(HashMap::new());
    }

    /// 排空所有残留未弹出的局部引用帧（供 `reset_capture()` 清理中途终止或超限留下的栈帧；保留 GlobalRef）
    pub(crate) fn drain_local_frames(&mut self) {
        while !self.local_frames.is_empty() {
            let _ = self.pop_local_frame(JObjectRef::NULL);
        }
    }

    /// 弹出当前局部引用帧，精确扣减本帧新增/retain 的 LocalRef 计数并回收无引用对象（可选将 `keep` 移交到外层帧）
    pub fn pop_local_frame(&mut self, keep: JObjectRef) -> usize {
        let Some(frame) = self.local_frames.pop() else {
            return 0;
        };
        // 按 JNI 规范：若指定了非空 `keep`，先在外层帧为其建立 1 个新的 LocalRef
        if !keep.is_null() && self.objects.contains_key(&keep.0) {
            self.retain_local(keep);
        }

        // 扣减本帧登记的全部 LocalRef 计数
        for (&h, &frame_cnt) in &frame {
            if let Some(cur) = self.local_refs.get_mut(&h) {
                if *cur <= frame_cnt {
                    self.local_refs.remove(&h);
                } else {
                    *cur -= frame_cnt;
                }
            }
        }

        // 不动点级联回收：不仅回收同帧对象，也在销毁容器后将其曾经持有的无引用子对象一并纳入回收队列
        self.reclaim_unreachable(frame.into_keys().collect())
    }

    /// 提取容器类 `JObject` 直接引用的全部子 `JObjectRef` 句柄
    fn collect_child_refs(obj: &JObject, out: &mut Vec<u64>) {
        match obj {
            JObject::ObjectArray(elems) => {
                for r in elems {
                    if !r.is_null() {
                        out.push(r.0);
                    }
                }
            }
            JObject::List { items, .. } | JObject::Iterator { items, .. } => {
                for r in items {
                    if !r.is_null() {
                        out.push(r.0);
                    }
                }
            }
            JObject::Map { entries, .. } => {
                for (k, v) in entries {
                    if !k.is_null() {
                        out.push(k.0);
                    }
                    if !v.is_null() {
                        out.push(v.0);
                    }
                }
            }
            JObject::Custom { fields, .. } => {
                for v in fields.values() {
                    if let Some(r) = v.as_object() {
                        if !r.is_null() {
                            out.push(r.0);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// 不动点级联回收无 LocalRef / GlobalRef / 外部容器引用的对象（并自动级联回收被拆毁容器释放出的子对象）
    fn reclaim_unreachable(&mut self, initial: Vec<u64>) -> usize {
        let mut pending = initial;
        let mut removed = 0usize;
        loop {
            let mut next_pending = Vec::new();
            let mut progress = false;
            for h in pending {
                if self.local_refs.contains_key(&h)
                    || self.global_refs.contains_key(&h)
                    || !self.objects.contains_key(&h)
                {
                    continue;
                }
                if self.is_referenced_by_container(JObjectRef(h)) {
                    next_pending.push(h);
                } else if let Some(obj) = self.objects.remove(&h) {
                    self.array_class_names.remove(&h);
                    removed += 1;
                    progress = true;
                    Self::collect_child_refs(&obj, &mut next_pending);
                }
            }
            if !progress || next_pending.is_empty() {
                break;
            }
            pending = next_pending;
        }
        removed
    }

    /// 若给定句柄已无 LocalRef / GlobalRef / 容器引用，立即触发级联回收
    pub(crate) fn reclaim_if_unreachable(&mut self, r: JObjectRef) {
        if !r.is_null()
            && !self.local_refs.contains_key(&r.0)
            && !self.global_refs.contains_key(&r.0)
        {
            self.reclaim_unreachable(vec![r.0]);
        }
    }

    /// 绑定一个外部指定句柄（如真机捕获的原始 ART `jobject`/`jstring`/`jbyteArray` 句柄）为常驻 GlobalRef
    pub fn insert_external(&mut self, handle: u64, obj: JObject) -> JObjectRef {
        if handle == 0 {
            return JObjectRef::NULL;
        }
        let prev = self.objects.insert(handle, obj);
        self.array_class_names.remove(&handle);
        self.global_refs.entry(handle).or_insert(1);
        if let Some(old_obj) = prev {
            let mut children = Vec::new();
            Self::collect_child_refs(&old_obj, &mut children);
            if !children.is_empty() {
                self.reclaim_unreachable(children);
            }
        }
        JObjectRef(handle)
    }

    /// 检查句柄是否已在桌面 `ObjectTable` 中注册（用于 What-If Hybrid JNI 分流判定）
    pub fn contains_handle(&self, r: JObjectRef) -> bool {
        !r.is_null() && self.objects.contains_key(&r.0)
    }

    /// 分配一个 LocalRef 句柄（初始局部引用计数 = 1；自动跳过已被 `insert_external` 占用的句柄）
    pub fn add_local(&mut self, obj: JObject) -> JObjectRef {
        while self.next_handle == 0 || self.objects.contains_key(&self.next_handle) {
            self.next_handle = self.next_handle.wrapping_add(1);
        }
        let handle = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1);
        self.objects.insert(handle, obj);
        self.local_refs.insert(handle, 1);
        if let Some(top) = self.local_frames.last_mut() {
            *top.entry(handle).or_insert(0) += 1;
        }
        JObjectRef(handle)
    }

    /// 为已有对象增加一次 LocalRef 计数（用于 `NewLocalRef` 及 `StringBuilder.append` 等返回已有句柄的链式方法，
    /// 防止 C++ RAII `ScopedLocalRef` 析构调 `DeleteLocalRef` 误删仍在使用的对象本体）
    pub fn retain_local(&mut self, r: JObjectRef) -> JObjectRef {
        if r.is_null() || !self.objects.contains_key(&r.0) {
            return JObjectRef::NULL;
        }
        *self.local_refs.entry(r.0).or_insert(0) += 1;
        if let Some(top) = self.local_frames.last_mut() {
            *top.entry(r.0).or_insert(0) += 1;
        }
        r
    }

    /// 便捷创建 `jstring` LocalRef
    pub fn add_string(&mut self, s: impl Into<String>) -> JObjectRef {
        self.add_local(JObject::String(s.into()))
    }

    /// 便捷创建 `jbyteArray` LocalRef
    pub fn add_byte_array(&mut self, bytes: impl Into<Vec<u8>>) -> JObjectRef {
        self.add_local(JObject::ByteArray(bytes.into()))
    }

    /// 便捷创建 `jcharArray` (`[C`, UTF-16) LocalRef
    pub fn add_char_array(&mut self, chars: impl Into<Vec<u16>>) -> JObjectRef {
        self.add_local(JObject::CharArray(chars.into()))
    }

    /// 便捷创建 `jintArray` (`[I`) LocalRef
    pub fn add_int_array(&mut self, ints: impl Into<Vec<i32>>) -> JObjectRef {
        self.add_local(JObject::IntArray(ints.into()))
    }

    /// 便捷创建 `jlongArray` (`[J`) LocalRef
    pub fn add_long_array(&mut self, longs: impl Into<Vec<i64>>) -> JObjectRef {
        self.add_local(JObject::LongArray(longs.into()))
    }

    /// 便捷创建带元素类型信息的 `jobjectArray`（如 `elem_class = "[C"` -> `"[[C"`，`java/lang/String` -> `"[Ljava/lang/String;"`）
    pub fn add_object_array_with_class(
        &mut self,
        elem_class: &str,
        elems: Vec<JObjectRef>,
    ) -> JObjectRef {
        let r = self.add_local(JObject::ObjectArray(elems));
        let norm = elem_class.replace('.', "/");
        if !norm.is_empty() && norm != "<unknown>" && norm != "java/lang/Object" {
            let arr_cls = if norm.starts_with('[') {
                format!("[{norm}")
            } else {
                format!("[L{norm};")
            };
            self.array_class_names.insert(r.0, arr_cls);
        }
        r
    }

    /// 返回对象精确类名（优先返回 `NewObjectArray` 记录的多维/类型化数组类名如 `[[C`）
    pub fn object_class_name(&self, r: JObjectRef) -> Option<&str> {
        if r.is_null() {
            return None;
        }
        let obj = self.objects.get(&r.0)?;
        if let Some(cls) = self.array_class_names.get(&r.0) {
            return Some(cls.as_str());
        }
        Some(obj.class_name())
    }

    /// 复制某个对象数组的类型元数据（用于 `Object.clone()`）
    pub fn copy_array_class_name(&mut self, src: JObjectRef, dst: JObjectRef) {
        if dst.is_null() || !self.objects.contains_key(&dst.0) {
            return;
        }
        if let Some(cls) = self.array_class_names.get(&src.0).cloned() {
            self.array_class_names.insert(dst.0, cls);
        }
    }

    /// 查找或缓存 `jclass` 句柄（类名统一归一化为斜杠格式，如 `com/test/Native`）
    pub fn find_or_create_class(&mut self, name: &str) -> JObjectRef {
        let normalized = name.replace('.', "/");
        if let Some(&existing) = self.class_cache.get(&normalized) {
            return existing;
        }
        let r = self.add_local(JObject::Class {
            name: normalized.clone(),
        });
        // Class 对象默认常驻 GlobalRef，防止被 DeleteLocalRef 误回收
        self.new_global(r);
        self.class_cache.insert(normalized, r);
        r
    }

    /// 为已有对象增加 GlobalRef 计数
    pub fn new_global(&mut self, r: JObjectRef) -> JObjectRef {
        if r.is_null() || !self.objects.contains_key(&r.0) {
            return JObjectRef::NULL;
        }
        *self.global_refs.entry(r.0).or_insert(0) += 1;
        r
    }

    /// 释放 LocalRef；若无 GlobalRef 持有则销毁底层对象
    fn is_referenced_by_container(&self, r: JObjectRef) -> bool {
        self.objects.values().any(|obj| match obj {
            JObject::ObjectArray(elems) => elems.contains(&r),
            JObject::List { items, .. } | JObject::Iterator { items, .. } => items.contains(&r),
            JObject::Map { entries, .. } => entries.iter().any(|(k, v)| *k == r || *v == r),
            JObject::Custom { fields, .. } => fields.values().any(|v| v.as_object() == Some(r)),
            _ => false,
        })
    }

    pub fn delete_local(&mut self, r: JObjectRef) {
        if r.is_null() {
            return;
        }
        for frame in self.local_frames.iter_mut().rev() {
            if let Some(fcnt) = frame.get_mut(&r.0) {
                if *fcnt <= 1 {
                    frame.remove(&r.0);
                } else {
                    *fcnt -= 1;
                }
                break;
            }
        }
        if let Some(cnt) = self.local_refs.get_mut(&r.0) {
            if *cnt <= 1 {
                self.local_refs.remove(&r.0);
            } else {
                *cnt -= 1;
                return;
            }
        }
        if !self.local_refs.contains_key(&r.0) && !self.global_refs.contains_key(&r.0) {
            self.reclaim_unreachable(vec![r.0]);
        }
    }

    /// 减少 GlobalRef 计数；计数归零且无 LocalRef 持有则销毁底层对象并级联回收无引用子对象
    pub fn delete_global(&mut self, r: JObjectRef) {
        if r.is_null() {
            return;
        }
        if let Some(cnt) = self.global_refs.get_mut(&r.0) {
            if *cnt <= 1 {
                self.global_refs.remove(&r.0);
            } else {
                *cnt -= 1;
            }
        }
        if !self.global_refs.contains_key(&r.0) && !self.local_refs.contains_key(&r.0) {
            self.reclaim_unreachable(vec![r.0]);
        }
    }

    pub fn get(&self, r: JObjectRef) -> Option<&JObject> {
        if r.is_null() {
            None
        } else {
            self.objects.get(&r.0)
        }
    }

    pub fn get_mut(&mut self, r: JObjectRef) -> Option<&mut JObject> {
        if r.is_null() {
            None
        } else {
            self.objects.get_mut(&r.0)
        }
    }

    pub fn get_string(&self, r: JObjectRef) -> Option<&str> {
        match self.get(r)? {
            JObject::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn get_bytes(&self, r: JObjectRef) -> Option<&[u8]> {
        match self.get(r)? {
            JObject::ByteArray(b) => Some(b.as_slice()),
            _ => None,
        }
    }

    pub fn get_chars(&self, r: JObjectRef) -> Option<&[u16]> {
        match self.get(r)? {
            JObject::CharArray(c) => Some(c.as_slice()),
            _ => None,
        }
    }

    pub fn get_ints(&self, r: JObjectRef) -> Option<&[i32]> {
        match self.get(r)? {
            JObject::IntArray(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn get_longs(&self, r: JObjectRef) -> Option<&[i64]> {
        match self.get(r)? {
            JObject::LongArray(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn len(&self) -> usize {
        self.objects.len()
    }

    pub fn is_empty(&self) -> bool {
        self.objects.is_empty()
    }

    /// 返回 JNI `jobjectRefType`: 0=Invalid, 1=Local, 2=Global
    pub fn ref_type(&self, r: JObjectRef) -> u64 {
        if r.is_null() || !self.objects.contains_key(&r.0) {
            0
        } else if self.global_refs.contains_key(&r.0) {
            2
        } else if self.local_refs.contains_key(&r.0) {
            1
        } else {
            0
        }
    }

    pub(crate) fn export_raw(&self) -> ObjectTableRaw {
        ObjectTableRaw {
            next_handle: self.next_handle,
            objects: self.objects.iter().map(|(&k, v)| (k, v.clone())).collect(),
            local_refs: self.local_refs.iter().map(|(&k, &cnt)| (k, cnt)).collect(),
            global_refs: self.global_refs.iter().map(|(&k, &v)| (k, v)).collect(),
            class_cache: self
                .class_cache
                .iter()
                .map(|(k, &v)| (k.clone(), v))
                .collect(),
            local_frames: self
                .local_frames
                .iter()
                .map(|f| f.iter().map(|(&k, &v)| (k, v)).collect())
                .collect(),
            array_class_names: self
                .array_class_names
                .iter()
                .map(|(&k, v)| (k, v.clone()))
                .collect(),
        }
    }

    pub(crate) fn from_raw(raw: ObjectTableRaw) -> Self {
        let local_refs: HashMap<u64, usize> = raw
            .local_refs
            .into_iter()
            .filter(|&(_, cnt)| cnt > 0)
            .collect();
        let local_frames: Vec<HashMap<u64, usize>> = raw
            .local_frames
            .into_iter()
            .map(|entries| entries.into_iter().filter(|&(_, cnt)| cnt > 0).collect())
            .collect();
        let objects: HashMap<u64, JObject> = raw.objects.into_iter().collect();
        let array_class_names = raw
            .array_class_names
            .into_iter()
            .filter(|(id, _)| objects.contains_key(id))
            .collect();
        Self {
            next_handle: raw.next_handle,
            objects,
            local_refs,
            global_refs: raw
                .global_refs
                .into_iter()
                .filter(|&(_, cnt)| cnt > 0)
                .collect(),
            class_cache: raw.class_cache.into_iter().collect(),
            local_frames,
            array_class_names,
        }
    }

    /// 计算从 `before` 到当前 `self` 的紧凑增量（用于二期时间旅行 JNI 回调录制）
    pub(crate) fn diff_since(&self, before: &ObjectTable) -> ObjectTableDelta {
        let mut upserted_objects = Vec::new();
        for (&id, obj) in &self.objects {
            if !before
                .objects
                .get(&id)
                .is_some_and(|prev| prev.bitwise_eq(obj))
            {
                upserted_objects.push((id, obj.clone()));
            }
        }
        let mut removed_objects = Vec::new();
        for &id in before.objects.keys() {
            if !self.objects.contains_key(&id) {
                removed_objects.push(id);
            }
        }
        let mut added_local_refs = Vec::new();
        for (&id, &cnt) in &self.local_refs {
            let prev = before.local_refs.get(&id).copied().unwrap_or(0);
            if cnt > prev {
                for _ in 0..(cnt - prev) {
                    added_local_refs.push(id);
                }
            }
        }
        let mut removed_local_refs = Vec::new();
        for (&id, &prev) in &before.local_refs {
            let cur = self.local_refs.get(&id).copied().unwrap_or(0);
            if prev > cur {
                for _ in 0..(prev - cur) {
                    removed_local_refs.push(id);
                }
            }
        }
        let mut updated_global_refs = Vec::new();
        for (&id, &cnt) in &self.global_refs {
            if before.global_refs.get(&id).copied() != Some(cnt) {
                updated_global_refs.push((id, cnt));
            }
        }
        for &id in before.global_refs.keys() {
            if !self.global_refs.contains_key(&id) {
                updated_global_refs.push((id, 0));
            }
        }
        let mut added_class_cache = Vec::new();
        for (name, &r) in &self.class_cache {
            if before.class_cache.get(name).copied() != Some(r) {
                added_class_cache.push((name.clone(), r));
            }
        }
        let local_frames = (self.local_frames != before.local_frames).then(|| {
            self.local_frames
                .iter()
                .map(|f| f.iter().map(|(&k, &v)| (k, v)).collect())
                .collect()
        });
        let mut upserted_array_class_names = Vec::new();
        for (&id, cls) in &self.array_class_names {
            if before.array_class_names.get(&id) != Some(cls) {
                upserted_array_class_names.push((id, cls.clone()));
            }
        }
        let mut removed_array_class_names = Vec::new();
        for &id in before.array_class_names.keys() {
            if !self.array_class_names.contains_key(&id) {
                removed_array_class_names.push(id);
            }
        }
        ObjectTableDelta {
            next_handle: self.next_handle,
            upserted_objects,
            removed_objects,
            added_local_refs,
            removed_local_refs,
            updated_global_refs,
            added_class_cache,
            local_frames,
            upserted_array_class_names,
            removed_array_class_names,
        }
    }

    /// 将录制到的 `ObjectTableDelta` 确定性地应用到当前对象表（保持所有句柄 ID 与录制时完全一致）
    pub(crate) fn apply_delta(&mut self, delta: &ObjectTableDelta) {
        self.next_handle = delta.next_handle;
        for &id in &delta.removed_objects {
            self.objects.remove(&id);
            self.array_class_names.remove(&id);
        }
        for (id, obj) in &delta.upserted_objects {
            self.objects.insert(*id, obj.clone());
        }
        for &id in &delta.removed_array_class_names {
            self.array_class_names.remove(&id);
        }
        for (id, cls) in &delta.upserted_array_class_names {
            if self.objects.contains_key(id) {
                self.array_class_names.insert(*id, cls.clone());
            }
        }
        for &id in &delta.removed_local_refs {
            if let Some(cnt) = self.local_refs.get_mut(&id) {
                if *cnt <= 1 {
                    self.local_refs.remove(&id);
                } else {
                    *cnt -= 1;
                }
            }
        }
        for &id in &delta.added_local_refs {
            *self.local_refs.entry(id).or_insert(0) += 1;
        }
        for &(id, cnt) in &delta.updated_global_refs {
            if cnt == 0 {
                self.global_refs.remove(&id);
            } else {
                self.global_refs.insert(id, cnt);
            }
        }
        for (name, r) in &delta.added_class_cache {
            self.class_cache.insert(name.clone(), *r);
        }
        if let Some(ref frames) = delta.local_frames {
            self.local_frames = frames
                .iter()
                .map(|entries| entries.iter().copied().collect())
                .collect();
        }
    }
}

/// 单次 JNI 外部回调产生的 `ObjectTable` 紧凑增量（供二期时间旅行事件日志使用）
#[derive(Debug, Clone, Default)]
pub struct ObjectTableDelta {
    pub next_handle: u64,
    pub upserted_objects: Vec<(u64, JObject)>,
    pub removed_objects: Vec<u64>,
    pub added_local_refs: Vec<u64>,
    pub removed_local_refs: Vec<u64>,
    pub updated_global_refs: Vec<(u64, usize)>,
    pub added_class_cache: Vec<(String, JObjectRef)>,
    pub local_frames: Option<Vec<Vec<(u64, usize)>>>,
    pub upserted_array_class_names: Vec<(u64, String)>,
    pub removed_array_class_names: Vec<u64>,
}

/// `ObjectTable` 原始可序列化表示（供 `.rtape` 磁带使用）
#[derive(Debug, Clone)]
pub(crate) struct ObjectTableRaw {
    pub next_handle: u64,
    pub objects: Vec<(u64, JObject)>,
    pub local_refs: Vec<(u64, usize)>,
    pub global_refs: Vec<(u64, usize)>,
    pub class_cache: Vec<(String, JObjectRef)>,
    pub local_frames: Vec<Vec<(u64, usize)>>,
    pub array_class_names: Vec<(u64, String)>,
}
