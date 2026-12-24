function [c, E, cov] = hc_lm_fit(X, Y, spec, c0, n_iter)
%HC_LM_FIT Levenberg-Marquardt highest-PSNR filter of one LR-HR pair (free normalised amplitudes).
%   cov is the Laplace covariance sigma^2 (J'J)^-1 of the free normalised amplitudes.
if nargin < 5, n_iter = 8; end
s = spec.scale; fr = spec.free;
a = spec.D * c0(:) / sqrt(s);
af = a(fr);
G = spec.Dinv(:, fr) * sqrt(s);
to_c = @(af) tohalf(spec, af);
yv = reshape(Y', [], 1);
[Yh, Jc] = hc_wzp_jacobian(X, spec, to_c(af));
J = Jc * G; r = yv - reshape(Yh', [], 1); E = r' * r; lam = 1e-3;
if all(sum(J .^ 2, 1) <= 1e-12 * sum(yv .^ 2)), n_iter = 0; end  % no edge in the image: every filter fits, keep c0
for it = 1:n_iter
    JTJ = J' * J; g = J' * r; Dg = diag(max(diag(JTJ), 1e-12));
    improved = false;
    for trial = 1:12
        an = af + (JTJ + lam * Dg) \ g;
        rn = yv - reshape(hc_wzp(X, hc_half_to_full(spec, to_c(an)), s)', [], 1);
        En = rn' * rn;
        if En < E
            af = an; E = En; lam = max(lam / 3, 1e-12); improved = true; break;
        end
        lam = lam * 4;
    end
    if ~improved, break; end
    [Yh, Jc] = hc_wzp_jacobian(X, spec, to_c(af));
    J = Jc * G; r = yv - reshape(Yh', [], 1);
end
if n_iter > 0
    af = hc_polish(af, @(q) equations(X, spec, to_c(q), G, yv));
    [Yh, Jc] = hc_wzp_jacobian(X, spec, to_c(af));
    J = Jc * G; r = yv - reshape(Yh', [], 1); E = min(E, r' * r);
end
sigma2 = E / max(numel(r) - numel(fr), 1);
cov = hc_laplace_covariance(J' * J, sigma2, sum(yv .^ 2));
c = to_c(af);
end

function [H, g] = equations(X, spec, c, G, yv)
[Yh, Jc] = hc_wzp_jacobian(X, spec, c);
J = Jc * G; H = J' * J; g = J' * (yv - reshape(Yh', [], 1));
end

function c = tohalf(spec, af)
A = zeros(spec.M, 1);
A(spec.fixed_bins) = spec.fixed_vals;
A(spec.free) = af * sqrt(spec.scale);
c = spec.Dinv * A;
end
