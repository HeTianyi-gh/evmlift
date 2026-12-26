//! Tells the system how to unwind generated code, so that a panic of the host can pass through it.

use cranelift_codegen::isa::unwind::UnwindInfo;
use cranelift_codegen::{CodegenError, CompiledCode};
use cranelift_jit::JITModule;
use cranelift_module::{FuncId, Module, ModuleError};

pub use system::{Definition, UnwindTable};

fn unsupported() -> ModuleError {
    CodegenError::Unsupported("unwinding on this system".into()).into()
}

#[cfg(unix)]
mod system {
    use super::*;
    use cranelift_codegen::gimli::RunTimeEndian;
    use cranelift_codegen::gimli::write::{Address, EhFrame, EndianVec, FrameTable};
    use cranelift_codegen::isa::unwind::systemv;

    unsafe extern "C" {
        fn __register_frame(entry: *const u8);
        fn __deregister_frame(entry: *const u8);
    }

    pub struct Definition {
        function: FuncId,
        info: systemv::UnwindInfo,
    }

    impl Definition {
        pub fn new(module: &mut JITModule, function: FuncId, code: &CompiledCode) -> Result<Definition, ModuleError> {
            match code.create_unwind_info(module.isa())? {
                Some(UnwindInfo::SystemV(info)) => Ok(Definition { function, info }),
                _ => Err(unsupported()),
            }
        }
    }

    /// Registered until it is dropped.
    pub struct UnwindTable {
        eh_frame: Vec<u8>,
        /// Where the function's entry starts, after the common part that it refers to.
        entry: usize,
    }

    impl UnwindTable {
        /// # Safety
        /// The module is the one of the definition. It is finalized, and its code outlives the table.
        pub unsafe fn register(module: &JITModule, definition: Definition) -> Result<UnwindTable, ModuleError> {
            let start = module.get_finalized_function(definition.function);
            let mut table = FrameTable::default();
            let common = table.add_cie(module.isa().create_systemv_cie().ok_or_else(unsupported)?);
            table.add_fde(common, definition.info.to_fde(Address::Constant(start as u64)));
            let mut out = EhFrame(EndianVec::new(RunTimeEndian::default()));
            table.write_eh_frame(&mut out).map_err(|_| unsupported())?;
            let mut eh_frame = out.0.into_vec();
            let entry = 4 + u32::from_ne_bytes(eh_frame[..4].try_into().unwrap()) as usize;
            // GCC's unwinder expects a list of entries that ends with a zero, and LLVM's (macOS, musl) a single entry.
            // A list of one suits both.
            eh_frame.extend([0; 4]);
            // SAFETY: the entry is complete, and stays in place until `drop`.
            unsafe { __register_frame(eh_frame[entry..].as_ptr()) };
            Ok(UnwindTable { eh_frame, entry })
        }
    }

    impl Drop for UnwindTable {
        fn drop(&mut self) {
            // SAFETY: `register` registered it.
            unsafe { __deregister_frame(self.eh_frame[self.entry..].as_ptr()) }
        }
    }
}

#[cfg(windows)]
mod system {
    use super::*;
    use cranelift_codegen::ir::Signature;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn RtlAddFunctionTable(entries: *const Entry, count: u32, base: u64) -> u8;
        fn RtlDeleteFunctionTable(entries: *const Entry) -> u8;
    }

    /// `RUNTIME_FUNCTION`: addresses relative to a base.
    #[repr(C)]
    struct Entry {
        start: u32,
        end: u32,
        info: u32,
    }

    pub struct Definition {
        function: FuncId,
        len: usize,
        info: FuncId,
    }

    impl Definition {
        pub fn new(module: &mut JITModule, function: FuncId, code: &CompiledCode) -> Result<Definition, ModuleError> {
            let Some(UnwindInfo::WindowsX64(info)) = code.create_unwind_info(module.isa())? else {
                return Err(unsupported());
            };
            let mut bytes = vec![0; info.emit_size()];
            info.emit(&mut bytes);
            // An entry can only refer to what is near the code, so this goes where the code goes.
            let info = module.declare_anonymous_function(&Signature::new(module.isa().default_call_conv()))?;
            module.define_function_bytes(info, 4, &bytes, &[])?;
            Ok(Definition { function, len: code.code_buffer().len(), info })
        }
    }

    /// Registered until it is dropped.
    pub struct UnwindTable(Box<Entry>);

    impl UnwindTable {
        /// # Safety
        /// The module is the one of the definition. It is finalized, and its code outlives the table.
        pub unsafe fn register(module: &JITModule, definition: Definition) -> Result<UnwindTable, ModuleError> {
            let start = module.get_finalized_function(definition.function) as usize;
            let info = module.get_finalized_function(definition.info) as usize;
            let base = start.min(info);
            let relative = |address: usize| u32::try_from(address - base).map_err(|_| unsupported());
            let end = relative(start + definition.len)?;
            let entry = Box::new(Entry { start: relative(start)?, end, info: relative(info)? });
            // SAFETY: the entry is complete, and stays in place until `drop`.
            match unsafe { RtlAddFunctionTable(&*entry, 1, base as u64) } {
                0 => Err(unsupported()),
                _ => Ok(UnwindTable(entry)),
            }
        }
    }

    impl Drop for UnwindTable {
        fn drop(&mut self) {
            // SAFETY: `register` registered it.
            unsafe { RtlDeleteFunctionTable(&*self.0) };
        }
    }
}
