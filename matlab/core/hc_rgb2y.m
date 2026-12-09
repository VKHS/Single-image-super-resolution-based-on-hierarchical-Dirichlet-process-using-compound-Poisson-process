function y = hc_rgb2y(rgb)
%HC_RGB2Y BT.601 luma of MATLAB rgb2ycbcr on the 0..255 scale (grey images are replicated).
rgb = double(rgb);
if size(rgb, 3) == 1, rgb = repmat(rgb, 1, 1, 3); end
y = 16 + (65.481 * rgb(:, :, 1) + 128.553 * rgb(:, :, 2) + 24.966 * rgb(:, :, 3)) / 255;
end
