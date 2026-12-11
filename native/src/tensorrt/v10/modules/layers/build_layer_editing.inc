JYPPX_StatusCode jyppx_trt10_layer_input_has_tensor(JYPPX_TensorRtLayer* layer, int32_t index, int32_t* out_has_tensor)
{
    auto status = jyppx::tensorrt::validate_output_pointer(out_has_tensor, "out_has_tensor");
    if (status != JYPPX_STATUS_OK) return status;
    *out_has_tensor = 0;
    status = jyppx::tensorrt::validate_handle(layer, kLine, JYPPX_TENSORRT_OBJECT_KIND_LAYER, "layer");
    if (status != JYPPX_STATUS_OK) return status;
#if JYPPX_HAS_TENSORRT
    auto* payload = get_layer_payload(layer);
    if (payload == nullptr || index < 0 || index >= payload->getNbInputs()) return JYPPX_STATUS_INVALID_ARGUMENT;
    *out_has_tensor = payload->getInput(index) != nullptr ? 1 : 0;
    return JYPPX_STATUS_OK;
#else
    (void)index;
    return jyppx::tensorrt::report_vendor_missing(kLine, "layer optional input query");
#endif
}

JYPPX_StatusCode jyppx_trt10_layer_set_input(JYPPX_TensorRtLayer* layer, int32_t index, JYPPX_TensorRtTensor* tensor)
{
    auto status = jyppx::tensorrt::validate_handle(layer, kLine, JYPPX_TENSORRT_OBJECT_KIND_LAYER, "layer");
    if (status != JYPPX_STATUS_OK) return status;
    status = jyppx::tensorrt::validate_handle(tensor, kLine, JYPPX_TENSORRT_OBJECT_KIND_TENSOR, "tensor");
    if (status != JYPPX_STATUS_OK) return status;
#if JYPPX_HAS_TENSORRT
    auto* payload = get_layer_payload(layer);
    auto* input = get_payload<nvinfer1::ITensor>(tensor);
    if (payload == nullptr || input == nullptr || index < 0 || index >= payload->getNbInputs())
    {
        jyppx::common::set_last_error(JYPPX_ERROR_CATEGORY_TENSORRT, "Layer input replacement requires an existing input slot.");
        return JYPPX_STATUS_INVALID_ARGUMENT;
    }
    payload->setInput(index, *input);
    return payload->getInput(index) == input ? JYPPX_STATUS_OK : JYPPX_STATUS_INVALID_STATE;
#else
    (void)index;
    return jyppx::tensorrt::report_vendor_missing(kLine, "layer input replacement");
#endif
}

JYPPX_StatusCode jyppx_trt10_convolution_layer_copy_weights(JYPPX_TensorRtLayer* layer, int32_t bias, int32_t data_type, void* destination, size_t element_count)
{
    auto status = jyppx::tensorrt::validate_handle(layer, kLine, JYPPX_TENSORRT_OBJECT_KIND_LAYER, "layer");
    if (status != JYPPX_STATUS_OK) return status;
#if JYPPX_HAS_TENSORRT
    auto* payload = get_layer_payload(layer);
    if (payload == nullptr || payload->getType() != nvinfer1::LayerType::kCONVOLUTION || (bias != 0 && bias != 1)) return JYPPX_STATUS_INVALID_ARGUMENT;
    const auto* convolution = static_cast<nvinfer1::IConvolutionLayer*>(payload);
    const auto weights = bias != 0 ? convolution->getBiasWeights() : convolution->getKernelWeights();
    const size_t element_size = get_data_type_size(data_type);
    if (weights.count < 0 || static_cast<uint64_t>(weights.count) != element_count || static_cast<int32_t>(weights.type) != data_type ||
        element_size == 0U || element_count > 536870912U / element_size ||
        (element_count != 0U && (weights.values == nullptr || destination == nullptr)))
    {
        jyppx::common::set_last_error(JYPPX_ERROR_CATEGORY_TENSORRT, "Convolution weight copy requires an exact count/type within 512 MiB.");
        return JYPPX_STATUS_INVALID_ARGUMENT;
    }
    if (element_count != 0U) std::memcpy(destination, weights.values, element_count * element_size);
    return JYPPX_STATUS_OK;
#else
    (void)bias; (void)data_type; (void)destination; (void)element_count;
    return jyppx::tensorrt::report_vendor_missing(kLine, "convolution weights copy");
#endif
}

JYPPX_StatusCode jyppx_trt10_convolution_layer_set_weights(JYPPX_TensorRtLayer* layer, int32_t data_type,
    const void* kernel_values, size_t kernel_count, const void* bias_values, size_t bias_count)
{
    auto status = jyppx::tensorrt::validate_handle(layer, kLine, JYPPX_TENSORRT_OBJECT_KIND_LAYER, "layer");
    if (status != JYPPX_STATUS_OK) return status;
#if JYPPX_HAS_TENSORRT
    auto* reference = get_layer_reference_payload(layer);
    if (reference == nullptr || reference->layer == nullptr || reference->layer->getType() != nvinfer1::LayerType::kCONVOLUTION ||
        (data_type != static_cast<int32_t>(nvinfer1::DataType::kFLOAT) && data_type != static_cast<int32_t>(nvinfer1::DataType::kHALF))) return JYPPX_STATUS_INVALID_ARGUMENT;
    auto* convolution = static_cast<nvinfer1::IConvolutionLayer*>(reference->layer);
    const auto old_kernel = convolution->getKernelWeights(), old_bias = convolution->getBiasWeights();
    const size_t size = get_data_type_size(data_type);
    if (old_kernel.count <= 0 || old_bias.count < 0 || static_cast<uint64_t>(old_kernel.count) != kernel_count ||
        static_cast<uint64_t>(old_bias.count) != bias_count || kernel_count > 536870912U / size || bias_count > 536870912U / size - kernel_count)
    {
        jyppx::common::set_last_error(JYPPX_ERROR_CATEGORY_TENSORRT, "Replacement convolution weights must preserve counts within 512 MiB.");
        return JYPPX_STATUS_INVALID_ARGUMENT;
    }
    // Complete both copies before changing vendor pointers.
    std::vector<std::vector<uint8_t>> copies(2);
    status = copy_optional_weights(data_type, kernel_values, kernel_count, "Convolution kernel", true, &copies[0]);
    if (status != JYPPX_STATUS_OK) return status;
    status = copy_optional_weights(data_type, bias_values, bias_count, "Convolution bias", false, &copies[1]);
    if (status != JYPPX_STATUS_OK) return status;
    const auto& kernel = copies[0];
    const auto& bias = copies[1];
    convolution->setKernelWeights({static_cast<nvinfer1::DataType>(data_type), kernel.data(), static_cast<int64_t>(kernel_count)});
    convolution->setBiasWeights({static_cast<nvinfer1::DataType>(data_type), bias.empty() ? nullptr : bias.data(), static_cast<int64_t>(bias_count)});
    reference->owned_weight_blobs = std::move(copies);
    return JYPPX_STATUS_OK;
#else
    (void)data_type; (void)kernel_values; (void)kernel_count; (void)bias_values; (void)bias_count;
    return jyppx::tensorrt::report_vendor_missing(kLine, "convolution weights replacement");
#endif
}
