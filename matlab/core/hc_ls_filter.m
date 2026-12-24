function [c, E, cov, a] = hc_ls_filter(st, spec, c0)
%HC_LS_FILTER Highest-PSNR half filter from the statistics of hc_pair_statistics (damped Gauss-Newton).
%   Returns the quantities of hc_lm_fit without touching the images; add the statistics of several pairs for
%   the pooled filter of an image bank.
M = spec.M; fr = spec.free;
if nargin < 3, c0 = hc_daub8_start(spec); end
a = spec.D * c0(:) / sqrt(spec.scale);
a(spec.fixed_bins) = spec.fixed_vals / sqrt(spec.scale);
E = sse(st, a); lam = 1e-3;
[H, g] = normal_equations(st, a);
n_iter = 200;
if all(diag(H(fr, fr)) <= 1e-12 * st.yy), n_iter = 0; end       % no edge in the image: every filter fits, keep c0
for it = 1:n_iter
    Hf = H(fr, fr); gf = g(fr); ok = false;
    for trial = 1:30
        d = (Hf + lam * diag(max(diag(Hf), 1e-12))) \ gf;
        an = a; an(fr) = an(fr) + d; En = sse(st, an);
        if En <= E, ok = true; break; end
        lam = lam * 4;
    end
    if ~ok, break; end
    a = an; E = En; lam = max(lam / 5, 1e-14);
    [H, g] = normal_equations(st, a);
    if max(abs(d)) < 1e-13, break; end
end
if n_iter > 0
    a(fr) = hc_polish(a(fr), @(q) free_equations(st, a, fr, q));
    H = normal_equations(st, a);
end
cov = hc_laplace_covariance(H(fr, fr), E / max(st.pixels - numel(fr), 1), st.yy);
c = spec.Dinv * (a * sqrt(spec.scale));
end

function [H, g] = free_equations(st, a, fr, q)
a(fr) = q;
[H, g] = normal_equations(st, a);
H = H(fr, fr); g = g(fr);
end

function E = sse(st, a)
aa = reshape(a * a', [], 1);
E = st.yy - 2 * a' * st.B * a + aa' * st.Q * aa;
end

function [JTJ, JTr] = normal_equations(st, a)
M = st.M; aa = reshape(a * a', [], 1);
q = reshape(st.Q * aa, M, M); q2 = reshape(st.Q' * aa, M, M);
Q4 = reshape(st.Q, M, M, M, M);                          % Q4(k, p, l, r) = <row part k p><column part l r>
Z = zeros(M, M);                                         % Z(k, l) = sum_pr Q4(k, p, l, r) a_p a_r
for k = 1:M
    for l = 1:M, Z(k, l) = a' * squeeze(Q4(k, :, l, :)) * a; end
end
JTJ = q + q2 + Z + Z';
JTr = (st.B * a + st.B' * a) - (q * a + q2 * a);
end
