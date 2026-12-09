function p = hc_psnr(ref, test, border)
%HC_PSNR PSNR on the 0..255 scale with an optional border excluded.
if nargin < 3, border = 0; end
d = double(ref) - double(test);
d = d(border + 1:end - border, border + 1:end - border);
e = mean(d(:) .^ 2);
p = 10 * log10(255 ^ 2 / e);
end
