function e = hc_estimate_noise(X)
%HC_ESTIMATE_NOISE Dispersion a and read noise of one noisy image, Var y = sigma_r^2 + a x (theory/noise.py).
%   4 x 4 orthonormal DCT blocks: blocks with little activity in twelve coefficients are selected, the
%   variance function is fitted to the three highest frequencies (docs/11, Proposition 17).
B = 4; q = 0.5; c2 = 4;
R = floor(size(X, 1) / B); C = floor(size(X, 2) / B);
E = hc_dct_matrix(B);
P = reshape(X(1:R * B, 1:C * B), B, R, B, C);
P = reshape(permute(P, [1 3 2 4]), B, B, R * C);
Z = zeros(B * B, R * C);
for i = 1:R * C, Z(:, i) = reshape(E * P(:, :, i) * E', [], 1); end
[j, i] = meshgrid(0:B - 1, 0:B - 1);
H = i(:) + j(:) >= 5; A = ~H; A(1) = false;
m = max(Z(1, :)' / B, 0); act = sum(Z(A, :) .^ 2, 1)'; W2 = Z(H, :)' .^ 2; df = sum(A);
V = max(median(W2(:)) / (2 * gammaincinv(0.5, 0.5)), 1e-6) * ones(size(m));
beta = gammainc(c2 / 2, 1.5) + c2 * gammainc(c2 / 2, 0.5, 'upper');
cut = 2 * gammaincinv(q, df / 2);
D = [ones(size(m)), m]; scale = max(mean(D, 1), 1e-12);
least = min(max(30, floor(numel(m) / 100)), numel(m));
th = [0; 0];
for it = 1:60
    r = act ./ V; keep = r < cut;
    if sum(keep) < least, rs = sort(r); keep = r <= rs(least); end
    t = mean(min(W2(keep, :) ./ V(keep), c2) / beta, 2);
    new = lsqnonneg(D(keep, :) ./ scale ./ V(keep), t) ./ scale';
    V = max(D * new, 1e-6);
    done = all(abs(new - th) <= 1e-6 * (abs(th) + 1e-9));
    th = new;
    if done, break; end
end
if th(2) < 1e-3 && th(1) < 1e-2, th = [0; 0]; end        % less than the rounding to grey levels: no noise
e = struct('a', th(2), 'sigma2', th(1), 'sigma_r', sqrt(th(1)), 'share', mean(keep));
end
