function s = hc_ssim(ref, test, border)
%HC_SSIM SSIM (Wang et al. 2004): 11x11 Gaussian window (sigma 1.5), K = (0.01, 0.03), 'valid' mean.
if nargin < 3, border = 0; end
x = double(ref(border + 1:end - border, border + 1:end - border));
y = double(test(border + 1:end - border, border + 1:end - border));
r = -5:5;
[a, b] = meshgrid(r, r);
w = exp(-(a .^ 2 + b .^ 2) / (2 * 1.5 ^ 2));
w = w / sum(w(:));
C1 = (0.01 * 255) ^ 2; C2 = (0.03 * 255) ^ 2;
f = @(z) conv2(z, rot90(w, 2), 'valid');
mx = f(x); my = f(y);
sxx = f(x .* x) - mx .^ 2; syy = f(y .* y) - my .^ 2; sxy = f(x .* y) - mx .* my;
m = ((2 * mx .* my + C1) .* (2 * sxy + C2)) ./ ((mx .^ 2 + my .^ 2 + C1) .* (sxx + syy + C2));
s = mean(m(:));
end
