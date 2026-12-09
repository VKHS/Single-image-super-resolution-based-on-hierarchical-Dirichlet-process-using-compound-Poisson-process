function y = hc_quantize(x)
%HC_QUANTIZE Round half away from zero and clip to 0..255 (uint8 conversion).
y = min(max(sign(x) .* floor(abs(x) + 0.5), 0), 255);
end
