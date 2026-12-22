{
  description = "ARMv8.0-A NEON Q4_K GEMV kernels for Hugging Face Kernels";

  inputs = {
    kernel-builder.url = "github:huggingface/kernels";
  };

  outputs = { self, kernel-builder }:
    kernel-builder.lib.genKernelFlakeOutputs {
      inherit self;
      path = ./.;
    };
}
