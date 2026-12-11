JYPPX_StatusCode jyppx_trt10_execution_context_set_host_shape_input(JYPPX_TensorRtExecutionContext* context,
    const char* tensor_name, const JYPPX_CudaPinnedMemory* memory, size_t value_count)
{
    try
    {
        auto status = jyppx::tensorrt::validate_handle(context, kLine, JYPPX_TENSORRT_OBJECT_KIND_EXECUTION_CONTEXT, "context");
        if (status != JYPPX_STATUS_OK) return status;
        status = validate_c_string(tensor_name, "tensor_name");
        if (status != JYPPX_STATUS_OK) return status;
        status = jyppx::cuda::validate_pinned_memory(memory, "memory");
        if (status != JYPPX_STATUS_OK) return status;
#if JYPPX_HAS_TENSORRT && JYPPX_HAS_CUDA_TOOLKIT && JYPPX_TENSORRT_VERSION_MAJOR_NUM == 10
        auto* payload = get_payload<nvinfer1::IExecutionContext>(context);
        auto* allocation = reinterpret_cast<const jyppx::cuda::PinnedMemoryObject*>(memory);
        if (payload == nullptr || allocation->pointer == nullptr) return JYPPX_STATUS_INVALID_STATE;
        const auto& engine = payload->getEngine();
        const auto dims = engine.getTensorShape(tensor_name);
        const size_t expected_count = dims.nbDims == 0 ? 1U :
            dims.nbDims == 1 && dims.d[0] > 0 ? static_cast<size_t>(dims.d[0]) : 0U;
        if (engine.getTensorIOMode(tensor_name) != nvinfer1::TensorIOMode::kINPUT ||
            engine.getTensorLocation(tensor_name) != nvinfer1::TensorLocation::kHOST ||
            !engine.isShapeInferenceIO(tensor_name) || engine.getTensorDataType(tensor_name) != nvinfer1::DataType::kINT32 ||
            engine.getTensorFormat(tensor_name) != nvinfer1::TensorFormat::kLINEAR ||
            engine.getTensorVectorizedDim(tensor_name) != -1 || engine.getTensorComponentsPerElement(tensor_name) > 1 ||
            value_count == 0U || value_count > 64U || expected_count != value_count ||
            allocation->size < value_count * sizeof(int32_t) ||
            reinterpret_cast<uintptr_t>(allocation->pointer) % alignof(int32_t) != 0U)
        {
            const auto message = std::string("Host shape input requires an exact scalar/vector Int32 shape-inference input, linear pinned storage, and 1..64 values: name=") + tensor_name +
                ", mode=" + std::to_string(static_cast<int32_t>(engine.getTensorIOMode(tensor_name))) +
                ", location=" + std::to_string(static_cast<int32_t>(engine.getTensorLocation(tensor_name))) +
                ", dtype=" + std::to_string(static_cast<int32_t>(engine.getTensorDataType(tensor_name))) +
                ", format=" + std::to_string(static_cast<int32_t>(engine.getTensorFormat(tensor_name))) +
                ", vector=" + std::to_string(engine.getTensorVectorizedDim(tensor_name)) +
                ", components=" + std::to_string(engine.getTensorComponentsPerElement(tensor_name)) +
                ", expectedValues=" + std::to_string(expected_count) + ", actualValues=" + std::to_string(value_count) +
                ", capacityBytes=" + std::to_string(allocation->size) + ".";
            jyppx::common::set_last_error(JYPPX_ERROR_CATEGORY_TENSORRT, message.c_str());
            return JYPPX_STATUS_INVALID_ARGUMENT;
        }
        const int32_t profile_index = payload->getOptimizationProfile();
        if (profile_index < 0) return JYPPX_STATUS_INVALID_STATE;
        const auto* minimum = engine.getProfileTensorValuesV2(tensor_name, profile_index, nvinfer1::OptProfileSelector::kMIN);
        const auto* maximum = engine.getProfileTensorValuesV2(tensor_name, profile_index, nvinfer1::OptProfileSelector::kMAX);
        const auto* legacy_minimum = minimum == nullptr ? engine.getProfileTensorValues(tensor_name, profile_index, nvinfer1::OptProfileSelector::kMIN) : nullptr;
        const auto* legacy_maximum = maximum == nullptr ? engine.getProfileTensorValues(tensor_name, profile_index, nvinfer1::OptProfileSelector::kMAX) : nullptr;
        if ((minimum == nullptr && legacy_minimum == nullptr) || (maximum == nullptr && legacy_maximum == nullptr)) return JYPPX_STATUS_INVALID_STATE;
        const auto* values = static_cast<const int32_t*>(allocation->pointer);
        for (size_t i = 0U; i < value_count; ++i)
            if (values[i] < (minimum != nullptr ? minimum[i] : legacy_minimum[i]) ||
                values[i] > (maximum != nullptr ? maximum[i] : legacy_maximum[i]))
            {
                jyppx::common::set_last_error(JYPPX_ERROR_CATEGORY_TENSORRT, "Host shape input value is outside its active profile bounds.");
                return JYPPX_STATUS_INVALID_ARGUMENT;
            }
        if (!payload->setTensorAddress(tensor_name, allocation->pointer))
        {
            jyppx::common::set_last_error(JYPPX_ERROR_CATEGORY_TENSORRT, "IExecutionContext::setTensorAddress rejected the Host shape input.");
            return JYPPX_STATUS_RUNTIME_ERROR;
        }
        return JYPPX_STATUS_OK;
#else
        (void)value_count;
        return jyppx::tensorrt::report_vendor_missing(kLine, "Host shape input requires TensorRT 10 and CUDA");
#endif
    }
    catch (const std::exception& exception)
    {
        return jyppx::tensorrt::report_vendor_exception(kLine, "Host shape input", exception.what());
    }
    catch (...)
    {
        return jyppx::tensorrt::report_vendor_exception(kLine, "Host shape input", "unknown native exception");
    }
}
