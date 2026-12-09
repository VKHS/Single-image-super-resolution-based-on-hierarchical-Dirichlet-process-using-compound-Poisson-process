function A = hc_analysis_matrix(f, n, stride, offset, mode)
%HC_ANALYSIS_MATRIX Sparse (n/stride x n) analysis operator (see dwt.py).
%   y(k) = sum_t f(t) x_ext(stride*k + t - offset), half-sample symmetric extension.
f = f(:)';
L = numel(f);
if nargin < 3, stride = 2; end
if nargin < 4 || isempty(offset), offset = floor((L - stride) / 2); end
if nargin < 5, mode = 'symmetric'; end
K = n / stride;
[t, k] = meshgrid(0:L-1, 0:K-1);
idx = stride * k + t - offset;
if strcmp(mode, 'symmetric')
    idx = mod(idx, 2 * n);
    idx(idx >= n) = 2 * n - 1 - idx(idx >= n);
else
    idx = mod(idx, n);
end
vals = repmat(f, K, 1);
A = sparse(k(:) + 1, idx(:) + 1, vals(:), K, n);
end
