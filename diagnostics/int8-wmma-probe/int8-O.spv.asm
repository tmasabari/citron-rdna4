; SPIR-V
; Version: 1.6
; Generator: Google Shaderc over Glslang; 11
; Bound: 49
; Schema: 0
               OpCapability Shader
               OpCapability Int8
               OpCapability StorageBuffer8BitAccess
               OpCapability VulkanMemoryModel
               OpCapability CooperativeMatrixKHR
               OpExtension "SPV_KHR_cooperative_matrix"
          %1 = OpExtInstImport "GLSL.std.450"
               OpMemoryModel Logical Vulkan
               OpEntryPoint GLCompute %4 "main" %17 %30 %46
               OpExecutionMode %4 LocalSize 32 1 1
               OpDecorate %_runtimearr_char ArrayStride 1
               OpDecorate %_struct_15 Block
               OpMemberDecorate %_struct_15 0 NonWritable
               OpMemberDecorate %_struct_15 0 Offset 0
               OpDecorate %17 NonWritable
               OpDecorate %17 Binding 0
               OpDecorate %17 DescriptorSet 0
               OpDecorate %_runtimearr_char_0 ArrayStride 1
               OpDecorate %_struct_28 Block
               OpMemberDecorate %_struct_28 0 NonWritable
               OpMemberDecorate %_struct_28 0 Offset 0
               OpDecorate %30 NonWritable
               OpDecorate %30 Binding 1
               OpDecorate %30 DescriptorSet 0
               OpDecorate %_runtimearr_int ArrayStride 4
               OpDecorate %_struct_44 Block
               OpMemberDecorate %_struct_44 0 Offset 0
               OpDecorate %46 Binding 2
               OpDecorate %46 DescriptorSet 0
       %void = OpTypeVoid
          %3 = OpTypeFunction %void
       %char = OpTypeInt 8 1
       %uint = OpTypeInt 32 0
     %uint_3 = OpConstant %uint 3
    %uint_16 = OpConstant %uint 16
     %uint_0 = OpConstant %uint 0
         %11 = OpTypeCooperativeMatrixKHR %char %uint_3 %uint_16 %uint_16 %uint_0
%_runtimearr_char = OpTypeRuntimeArray %char
 %_struct_15 = OpTypeStruct %_runtimearr_char
%_ptr_StorageBuffer__struct_15 = OpTypePointer StorageBuffer %_struct_15
         %17 = OpVariable %_ptr_StorageBuffer__struct_15 StorageBuffer
        %int = OpTypeInt 32 1
      %int_0 = OpConstant %int 0
%_ptr_StorageBuffer_char = OpTypePointer StorageBuffer %char
     %uint_1 = OpConstant %uint 1
         %24 = OpTypeCooperativeMatrixKHR %char %uint_3 %uint_16 %uint_16 %uint_1
%_runtimearr_char_0 = OpTypeRuntimeArray %char
 %_struct_28 = OpTypeStruct %_runtimearr_char_0
%_ptr_StorageBuffer__struct_28 = OpTypePointer StorageBuffer %_struct_28
         %30 = OpVariable %_ptr_StorageBuffer__struct_28 StorageBuffer
     %uint_2 = OpConstant %uint 2
         %34 = OpTypeCooperativeMatrixKHR %int %uint_3 %uint_16 %uint_16 %uint_2
         %37 = OpConstantComposite %34 %int_0
%_runtimearr_int = OpTypeRuntimeArray %int
 %_struct_44 = OpTypeStruct %_runtimearr_int
%_ptr_StorageBuffer__struct_44 = OpTypePointer StorageBuffer %_struct_44
         %46 = OpVariable %_ptr_StorageBuffer__struct_44 StorageBuffer
%_ptr_StorageBuffer_int = OpTypePointer StorageBuffer %int
          %4 = OpFunction %void None %3
          %5 = OpLabel
         %21 = OpAccessChain %_ptr_StorageBuffer_char %17 %int_0 %uint_0
         %22 = OpCooperativeMatrixLoadKHR %11 %21 %int_0 %uint_16 None
         %31 = OpAccessChain %_ptr_StorageBuffer_char %30 %int_0 %uint_0
         %32 = OpCooperativeMatrixLoadKHR %24 %31 %int_0 %uint_16 None
         %41 = OpCooperativeMatrixMulAddKHR %34 %22 %32 %37 MatrixASignedComponentsKHR|MatrixBSignedComponentsKHR|MatrixCSignedComponentsKHR|MatrixResultSignedComponentsKHR
         %48 = OpAccessChain %_ptr_StorageBuffer_int %46 %int_0 %uint_0
               OpCooperativeMatrixStoreKHR %48 %41 %int_0 %uint_16 None
               OpReturn
               OpFunctionEnd
