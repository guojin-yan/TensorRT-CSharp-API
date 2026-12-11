    JYPPX_StatusCode configure_readback(const uint64_t maximum_live_bytes)
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (maximum_live_bytes == 0U || attached_context_ != nullptr || !allocations_.empty()) return JYPPX_STATUS_INVALID_ARGUMENT;
        auto status = jyppx::cuda::map_cuda_status(cudaFree(nullptr), "initialize dynamic output CUDA context");
        if (status != JYPPX_STATUS_OK) return status;
        status = jyppx::cuda::map_cuda_status(cudaGetDevice(&device_ordinal_), "capture dynamic output device");
        if (status != JYPPX_STATUS_OK) return status;
        status = jyppx::cuda::get_current_driver_context(&driver_context_);
        if (status != JYPPX_STATUS_OK || driver_context_ == nullptr) return status == JYPPX_STATUS_OK ? JYPPX_STATUS_INVALID_STATE : status;
        maximum_live_bytes_ = maximum_live_bytes;
        readback_enabled_ = true;
        return JYPPX_STATUS_OK;
    }

    JYPPX_StatusCode validate_readback_affinity() const
    {
        int device = -1;
        auto status = jyppx::cuda::map_cuda_status(cudaGetDevice(&device), "validate dynamic output device");
        if (status != JYPPX_STATUS_OK) return status;
        void* context = nullptr;
        status = jyppx::cuda::get_current_driver_context(&context);
        if (status != JYPPX_STATUS_OK) return status;
        if (context == nullptr)
        {
            status = jyppx::cuda::map_cuda_status(cudaFree(nullptr), "initialize thread CUDA context");
            if (status != JYPPX_STATUS_OK) return status;
            status = jyppx::cuda::get_current_driver_context(&context);
            if (status != JYPPX_STATUS_OK) return status;
        }
        if (!readback_enabled_ || device != device_ordinal_ || context != driver_context_)
        {
            jyppx::common::set_last_error(JYPPX_ERROR_CATEGORY_TENSORRT, "Dynamic output CUDA device/context mismatch; restore the session creation context before Run.");
            return JYPPX_STATUS_INVALID_STATE;
        }
        return JYPPX_STATUS_OK;
    }

    JYPPX_StatusCode validate_readback_stream(const JYPPX_CudaStream* stream)
    {
        auto status = jyppx::cuda::validate_stream(stream, "dynamic output stream");
        if (status != JYPPX_STATUS_OK) return status;
        const auto native_stream = reinterpret_cast<const jyppx::cuda::StreamObject*>(stream)->handle;
        // Query capture first: other runtime/driver queries may invalidate an active capture.
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        status = jyppx::cuda::map_cuda_status(cudaStreamIsCapturing(native_stream, &capture), "validate dynamic output stream capture state");
        if (status != JYPPX_STATUS_OK) return status;
        if (capture != cudaStreamCaptureStatusNone)
        {
            jyppx::common::set_last_error(JYPPX_ERROR_CATEGORY_TENSORRT, "Synchronous dynamic inference does not accept a capturing CUDA stream.");
            return JYPPX_STATUS_INVALID_STATE;
        }
        status = validate_readback_affinity();
        if (status != JYPPX_STATUS_OK) return status;
        void* stream_context = nullptr;
        status = jyppx::cuda::get_driver_stream_context(native_stream, &stream_context);
        if (status != JYPPX_STATUS_OK) return status;
        if (stream_context != driver_context_)
        {
            jyppx::common::set_last_error(JYPPX_ERROR_CATEGORY_TENSORRT, "Caller stream CUDA device/context mismatch.");
            return JYPPX_STATUS_INVALID_ARGUMENT;
        }
        unsigned int flags = 0;
        status = jyppx::cuda::map_cuda_status(cudaStreamGetFlags(native_stream, &flags), "validate dynamic output stream context");
        if (status != JYPPX_STATUS_OK) return status;
        return JYPPX_STATUS_OK;
    }

    JYPPX_StatusCode validate_readback_input(const JYPPX_CudaMemory* memory, const uint64_t required_bytes)
    {
        auto status = validate_readback_affinity();
        if (status != JYPPX_STATUS_OK) return status;
        status = jyppx::cuda::validate_memory(memory, "caller device input");
        if (status != JYPPX_STATUS_OK) return status;
        const auto* allocation = reinterpret_cast<const jyppx::cuda::MemoryObject*>(memory);
        if (required_bytes == 0U || required_bytes > allocation->size || allocation->is_managed)
        {
            jyppx::common::set_last_error(JYPPX_ERROR_CATEGORY_TENSORRT, "Caller device input requires sufficient non-managed device memory.");
            return JYPPX_STATUS_INVALID_ARGUMENT;
        }
        void* allocation_context = nullptr;
        int32_t device = -1;
        status = jyppx::cuda::get_driver_memory_context(allocation->pointer, &allocation_context, &device);
        if (status != JYPPX_STATUS_OK) return status;
        if (allocation_context != driver_context_ || device != device_ordinal_)
        {
            jyppx::common::set_last_error(JYPPX_ERROR_CATEGORY_TENSORRT, "Caller device input CUDA device/context mismatch.");
            return JYPPX_STATUS_INVALID_ARGUMENT;
        }
        return JYPPX_STATUS_OK;
    }

    JYPPX_StatusCode begin_readback_run(const JYPPX_CudaStream* stream)
    {
        auto status = validate_readback_stream(stream);
        if (status != JYPPX_STATUS_OK) return status;
        const auto native_stream = reinterpret_cast<const jyppx::cuda::StreamObject*>(stream)->handle;
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (attached_context_ == nullptr || output_generation_ == UINT64_MAX) return JYPPX_STATUS_INVALID_STATE;
        readback_stream_ = native_stream;
        ++output_generation_;
        output_shape_ready_ = false;
        output_pointer_ = nullptr;
        run_failure_baseline_ = failure_count_.load();
        return JYPPX_STATUS_OK;
    }

    JYPPX_StatusCode readback_byte_count(uint64_t* bytes) const
    {
        if (!readback_enabled_ || !output_shape_ready_ || output_generation_ == 0U ||
            output_element_bytes_ == 0U || failure_count_.load() != run_failure_baseline_ || attached_context_ == nullptr)
        {
            jyppx::common::set_last_error(JYPPX_ERROR_CATEGORY_TENSORRT, "Dynamic output is not ready for this run; no completed shape/allocation is available.");
            return JYPPX_STATUS_NOT_READY;
        }
        uint64_t elements = 1U;
        for (int32_t i = 0; i < output_rank_; ++i)
        {
            const auto dimension = static_cast<uint64_t>(output_shape_[static_cast<size_t>(i)]);
            if (dimension != 0U && elements > UINT64_MAX / dimension) return JYPPX_STATUS_OUT_OF_MEMORY;
            elements *= dimension;
        }
        if (elements > UINT64_MAX / output_element_bytes_) return JYPPX_STATUS_OUT_OF_MEMORY;
        *bytes = elements * output_element_bytes_;
        const auto allocation = allocations_.find(output_pointer_);
        if (*bytes > 0U && (allocation == allocations_.end() || *bytes > allocation->second.capacity)) return JYPPX_STATUS_INVALID_STATE;
        return JYPPX_STATUS_OK;
    }

    JYPPX_StatusCode get_readback_shape(JYPPX_TensorRtDims* shape, uint64_t* generation)
    {
        auto status = validate_readback_affinity();
        if (status != JYPPX_STATUS_OK) return status;
        cudaStream_t stream = nullptr;
        uint64_t expected_generation = 0;
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            stream = readback_stream_;
            expected_generation = output_generation_;
        }
        // Callback code also takes state_mutex_; never wait for GPU completion while holding it.
        status = synchronize_readback_stream(stream);
        if (status != JYPPX_STATUS_OK) return status;
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (expected_generation != output_generation_) return JYPPX_STATUS_INVALID_STATE;
        uint64_t bytes = 0;
        status = readback_byte_count(&bytes);
        if (status != JYPPX_STATUS_OK) return status;
        shape->nb_dims = output_rank_;
        for (int32_t i = 0; i < output_rank_; ++i) shape->d[i] = static_cast<int32_t>(output_shape_[static_cast<size_t>(i)]);
        *generation = output_generation_;
        return JYPPX_STATUS_OK;
    }

    JYPPX_StatusCode copy_readback(const uint64_t generation, void* destination, const size_t size)
    {
        auto status = validate_readback_affinity();
        if (status != JYPPX_STATUS_OK) return status;
        std::lock_guard<std::mutex> lock(state_mutex_);
        uint64_t bytes = 0;
        status = readback_byte_count(&bytes);
        if (status != JYPPX_STATUS_OK) return status;
        if (generation != output_generation_ || bytes != size || (bytes != 0U && destination == nullptr)) return JYPPX_STATUS_INVALID_ARGUMENT;
        if (bytes == 0U) return JYPPX_STATUS_OK;
        status = synchronize_readback_stream(readback_stream_);
        if (status != JYPPX_STATUS_OK) return status;
        return jyppx::cuda::map_cuda_status(consume_test_fault(2) ? cudaErrorUnknown :
            cudaMemcpy(destination, output_pointer_, size, cudaMemcpyDeviceToHost), "dynamic output D2H");
    }

    JYPPX_StatusCode complete_readback_run()
    {
        auto status = validate_readback_affinity();
        if (status != JYPPX_STATUS_OK) return status;
        cudaStream_t stream = nullptr;
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (output_generation_ == 0U) return JYPPX_STATUS_INVALID_STATE;
            stream = readback_stream_;
        }
        return synchronize_readback_stream(stream);
    }

    JYPPX_StatusCode synchronize_readback_stream(cudaStream_t stream)
    {
        return jyppx::cuda::map_cuda_status(consume_test_fault(3) ? cudaErrorUnknown :
            cudaStreamSynchronize(stream), "complete dynamic output stream");
    }

    void get_readback_callback_counts(uint64_t* synchronous, uint64_t* asynchronous, uint64_t* nondefault_streams) const
    {
        *synchronous = sync_reallocate_count_.load();
        *asynchronous = async_reallocate_count_.load();
        *nondefault_streams = nondefault_async_stream_count_.load();
    }

    bool consume_test_fault(const int32_t kind) noexcept
    {
#if JYPPX_DYNAMIC_OUTPUT_TEST_HOOKS
        if (test_fault_kind_.load() != kind) return false;
        uint32_t remaining = test_fault_remaining_.load();
        while (remaining > 0U)
            if (test_fault_remaining_.compare_exchange_weak(remaining, remaining - 1U)) return true;
#else
        (void)kind;
#endif
        return false;
    }

#if JYPPX_DYNAMIC_OUTPUT_TEST_HOOKS
    JYPPX_StatusCode set_test_fault(const int32_t kind, const uint32_t count)
    {
        if (kind < 1 || kind > 4 || count == 0U || count > 16U) return JYPPX_STATUS_INVALID_ARGUMENT;
        test_fault_remaining_.store(count);
        test_fault_kind_.store(kind);
        return JYPPX_STATUS_OK;
    }
#endif

    JYPPX_StatusCode push_readback_context()
    {
        return readback_enabled_ && driver_context_ != nullptr ? jyppx::cuda::push_driver_context(driver_context_) : JYPPX_STATUS_INVALID_STATE;
    }
