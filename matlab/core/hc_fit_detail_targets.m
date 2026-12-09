function T = hc_fit_detail_targets(R, bank, scale, iters)
%HC_FIT_DETAIL_TARGETS Least-squares detail coefficients, min ||R - S_det(T)||^2 (conjugate gradients).
if nargin < 4, iters = 20; end
shp = size(R) / scale;
n = prod(shp);
nk = size(hc_detail_keys(scale), 1);
pack = @(T) cell2mat(cellfun(@(B) reshape(B', [], 1), T, 'UniformOutput', false));
A = @(img) pack(hc_detail_analysis(img, bank, scale));
S = @(v) hc_detail_synthesis(unpack(v, shp, nk, n), bank, scale, size(R));
b = A(R);
x = b;
if iters > 0
    r = b - A(S(x));
    p = r;
    rs = r' * r;
    for it = 1:iters
        if rs <= 1e-20, break; end
        Ap = A(S(p));
        al = rs / (p' * Ap);
        x = x + al * p;
        r = r - al * Ap;
        rsn = r' * r;
        p = r + (rsn / rs) * p;
        rs = rsn;
    end
end
T = unpack(x, shp, nk, n);
end

function T = unpack(v, shp, nk, n)
T = cell(nk, 1);
for q = 1:nk
    T{q} = reshape(v((q - 1) * n + 1:q * n), shp(2), shp(1))';
end
end
