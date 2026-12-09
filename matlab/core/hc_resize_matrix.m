function W = hc_resize_matrix(in_len, out_len, scale, method, antialias)
%HC_RESIZE_MATRIX Resampling matrix identical to MATLAB imresize (contributions), see resize.py.
if nargin < 4, method = 'bicubic'; end
if nargin < 5, antialias = true; end
switch method
    case 'bicubic',  kernel = @cubic;    width = 4;
    case 'bilinear', kernel = @triangle; width = 2;
    case 'lanczos3', kernel = @lanczos3; width = 6;
    case 'nearest',  kernel = @box;      width = 1; antialias = false;
end
if scale < 1 && antialias
    h = @(x) scale * kernel(scale * x);
    width = width / scale;
else
    h = kernel;
end
x = (1:out_len)';
u = x / scale + 0.5 * (1 - 1 / scale);
left = floor(u - width / 2);
P = ceil(width) + 2;
ind = left + (0:P-1);
w = h(u - ind);
w = w ./ sum(w, 2);
aux = [1:in_len, in_len:-1:1];
ind = aux(mod(ind - 1, numel(aux)) + 1);
rows = repmat((1:out_len)', 1, P);
W = full(sparse(rows(:), ind(:), w(:), out_len, in_len));
end

function f = cubic(x)
ax = abs(x); ax2 = ax .^ 2; ax3 = ax .^ 3;
f = (1.5 * ax3 - 2.5 * ax2 + 1) .* (ax <= 1) + (-0.5 * ax3 + 2.5 * ax2 - 4 * ax + 2) .* ((ax > 1) & (ax <= 2));
end

function f = triangle(x)
f = (x + 1) .* ((x >= -1) & (x < 0)) + (1 - x) .* ((x >= 0) & (x <= 1));
end

function f = box(x)
f = double((x >= -0.5) & (x < 0.5));
end

function f = lanczos3(x)
f = (3 * sin(pi * x) .* sin(pi * x / 3) + eps) ./ (pi ^ 2 * x .^ 2 / 3 + eps);
f = f .* (abs(x) < 3);
end
