template <typename TCallable>
static JYPPX_StatusCode with_output_readback_owner(JYPPX_TensorRtOutputAllocatorOwner* owner, TCallable&& callable) noexcept
{
    try
    {
#if JYPPX_HAS_TENSORRT && JYPPX_HAS_CUDA_TOOLKIT && JYPPX_TENSORRT_VERSION_MAJOR_NUM == 10
        OutputAllocatorCallbackOwner* payload = nullptr;
        auto status = get_output_allocator_callback_owner(owner, &payload);
        return status == JYPPX_STATUS_OK ? callable(*payload) : status;
#else
        (void)owner;
        (void)callable;
        return jyppx::tensorrt::report_vendor_missing(kLine, "TensorRT 10 dynamic output readback requires TensorRT 10 and CUDA");
#endif
    }
    catch (const std::exception& exception)
    {
        return jyppx::tensorrt::report_vendor_exception(kLine, "dynamic output readback", exception.what());
    }
    catch (...)
    {
        return jyppx::tensorrt::report_vendor_exception(kLine, "dynamic output readback", "unknown native exception");
    }
}

JYPPX_StatusCode jyppx_trt10_output_allocator_owner_configure_readback(JYPPX_TensorRtOutputAllocatorOwner* owner, uint64_t maximum_live_bytes)
{
    return with_output_readback_owner(owner, [&](auto& payload) { return payload.configure_readback(maximum_live_bytes); });
}

JYPPX_StatusCode jyppx_trt10_output_allocator_owner_begin_readback_run(JYPPX_TensorRtOutputAllocatorOwner* owner, const JYPPX_CudaStream* stream)
{
    return with_output_readback_owner(owner, [&](auto& payload) { return payload.begin_readback_run(stream); });
}

JYPPX_StatusCode jyppx_trt10_output_allocator_owner_get_readback_shape(JYPPX_TensorRtOutputAllocatorOwner* owner, JYPPX_TensorRtDims* out_shape, uint64_t* out_generation)
{
    if (out_shape == nullptr || out_generation == nullptr) return JYPPX_STATUS_INVALID_ARGUMENT;
    std::memset(out_shape, 0, sizeof(*out_shape));
    *out_generation = 0U;
    return with_output_readback_owner(owner, [&](auto& payload) { return payload.get_readback_shape(out_shape, out_generation); });
}

JYPPX_StatusCode jyppx_trt10_output_allocator_owner_copy_readback(JYPPX_TensorRtOutputAllocatorOwner* owner, uint64_t generation, void* destination, size_t size)
{
    return with_output_readback_owner(owner, [&](auto& payload) { return payload.copy_readback(generation, destination, size); });
}

JYPPX_StatusCode jyppx_trt10_output_allocator_owner_push_readback_context(JYPPX_TensorRtOutputAllocatorOwner* owner)
{
    return with_output_readback_owner(owner, [&](auto& payload) { return payload.push_readback_context(); });
}

JYPPX_StatusCode jyppx_trt10_output_allocator_owner_pop_readback_context(void)
{
    return jyppx::cuda::pop_driver_context();
}

JYPPX_StatusCode jyppx_trt10_output_allocator_owner_validate_readback_stream(JYPPX_TensorRtOutputAllocatorOwner* owner, const JYPPX_CudaStream* stream)
{
    return with_output_readback_owner(owner, [&](auto& payload) { return payload.validate_readback_stream(stream); });
}

JYPPX_StatusCode jyppx_trt10_output_allocator_owner_validate_readback_input(JYPPX_TensorRtOutputAllocatorOwner* owner, const JYPPX_CudaMemory* memory, uint64_t required_bytes)
{
    return with_output_readback_owner(owner, [&](auto& payload) { return payload.validate_readback_input(memory, required_bytes); });
}

JYPPX_StatusCode jyppx_trt10_output_allocator_owner_complete_readback_run(JYPPX_TensorRtOutputAllocatorOwner* owner)
{
    return with_output_readback_owner(owner, [&](auto& payload) { return payload.complete_readback_run(); });
}

JYPPX_StatusCode jyppx_trt10_output_allocator_owner_get_readback_callback_counts(JYPPX_TensorRtOutputAllocatorOwner* owner, uint64_t* out_synchronous, uint64_t* out_asynchronous, uint64_t* out_nondefault_streams)
{
    if (out_synchronous == nullptr || out_asynchronous == nullptr || out_nondefault_streams == nullptr) return JYPPX_STATUS_INVALID_ARGUMENT;
    *out_synchronous = *out_asynchronous = *out_nondefault_streams = 0U;
    return with_output_readback_owner(owner, [&](auto& payload) {
        payload.get_readback_callback_counts(out_synchronous, out_asynchronous, out_nondefault_streams);
        return JYPPX_STATUS_OK;
    });
}

#if JYPPX_DYNAMIC_OUTPUT_TEST_HOOKS
JYPPX_C_API(JYPPX_StatusCode) jyppx_trt10_output_allocator_owner_set_readback_test_fault(JYPPX_TensorRtOutputAllocatorOwner* owner, int32_t kind, uint32_t count)
{
    return with_output_readback_owner(owner, [&](auto& payload) { return payload.set_test_fault(kind, count); });
}
#endif
