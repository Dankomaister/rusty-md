//! Keep the launch ABI and the device entry points in a single declaration.
//! At the pinned revision the generated synchronous launchers build a Vec
//! of argument pointers on every call. Use the same embedded module loader
//! and cuda-core stream launcher with a fixed array for each signature.
//! Pass scalars and fixed-layout repr(C) DeviceCopy values by value.
//! Slices and tuples would require a different marshalling convention.

macro_rules! device_program {
    ($(#[kernel] pub fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $body:block)*) => {
        #[cuda_module]
        #[expect(dead_code, reason = "the generated Vec launchers only check ABI types")]
        #[expect(clippy::too_many_arguments, reason = "each launch argument is a separate ABI field")]
        mod entries {
            use super::*;
            $(#[kernel] pub fn $name($($arg: $ty),*) $body)*
        }

        mod kernels {
            use cuda_core::{CudaContext, CudaFunction, CudaStream, DriverError, LaunchConfig};
            use std::sync::Arc;

            // CudaFunction owns a reference to the immutable embedded module.
            pub(super) struct LoadedModule {
                pub(super) context: Arc<CudaContext>,
                $($name: CudaFunction,)*
            }

            pub(super) fn load(ctx: &Arc<CudaContext>) ->
                Result<LoadedModule, cuda_host::EmbeddedModuleError> {
                let code = super::entries::load(ctx)?;
                let module = code.as_cuda_module();
                Ok(LoadedModule {
                    context: ctx.clone(),
                    $($name: module.load_function(stringify!($name))?,)*
                })
            }

            impl LoadedModule {
                $(
                    /// # Safety
                    /// The caller must pass the owning context's stream,
                    /// valid launch geometry, and live device addresses
                    /// with the ownership and lengths in storage.rs.
                    #[inline]
                    #[allow(clippy::too_many_arguments)]
                    pub(super) unsafe fn $name(&self, stream: &CudaStream, config: LaunchConfig,
                                                  $(mut $arg: $ty),*) -> Result<(), DriverError> {
                        // Reject argument types with a different marshalling convention.
                        let _abi: unsafe fn(&super::entries::LoadedModule,
                            &CudaStream, LaunchConfig, $($ty),*) -> Result<(), DriverError>
                            = super::entries::LoadedModule::$name;
                        let mut parameters = [$((&raw mut $arg).cast()),*];
                        // SAFETY: Each argument is one value of the exact type in the
                        // kernel declaration above. cuLaunchKernel consumes the stack
                        // array and copies the values before returning. Device lifetimes
                        // and the indexing contract are the caller's responsibility.
                        unsafe {
                            cuda_core::launch_kernel_on_stream(&self.$name, config.grid_dim,
                                config.block_dim, config.shared_mem_bytes, stream, &mut parameters)
                        }
                    }
                )*
            }
        }
    };
}

pub(super) use device_program;
