function T = hc_interscale_predict(model, C)
%HC_INTERSCALE_PREDICT Level-0 detail bands of the relation C -> F (Bayesian model averaging).
%   P_s(k | f) ∝ pi0_k N(f; m_k, v_k);  w_b = (1/S) sum_s sum_k P_s(k | f) x' B_kb.
P = double(model.is_patch);
Z = hc_patches(C, P);
nrm = sqrt(sum(Z .^ 2, 2));
e = double(model.is_eps);
F = [Z ./ (nrm + e), log(e + nrm)];
F = (F - model.is_f_mean(:)') ./ model.is_f_std(:)';
Xr = [Z / double(model.is_x_scale), ones(size(Z, 1), 1)];
S = size(model.is_pi0, 1);
K = size(model.is_pi0, 2);
nb = size(model.is_B, 4);
out = zeros(size(Z, 1), nb);
for s = 1:S
    m = reshape(model.is_m(s, :, :), K, []);
    v = reshape(model.is_v(s, :, :), K, []);
    iv = 1 ./ v;
    lg = -0.5 * (F .^ 2) * iv' + F * (m .* iv)' - 0.5 * sum(m .^ 2 .* iv + log(v), 2)' ...
         + log(max(model.is_pi0(s, :), 1e-300));
    lg = lg - max(lg, [], 2);
    Pk = exp(lg);
    Pk = Pk ./ sum(Pk, 2);
    for b = 1:nb
        Bk = reshape(model.is_B(s, :, :, b), K, []);      % K x p
        out(:, b) = out(:, b) + sum(Pk .* (Xr * Bk'), 2);
    end
end
out = out / S * double(model.is_w_scale);
[R, Cc] = size(C);
T = cell(nb, 1);
for b = 1:nb
    T{b} = reshape(out(:, b), Cc, R)';
end
end
