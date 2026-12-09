function [Yh, J] = hc_wzp_jacobian(X, spec, c)
%HC_WZP_JACOBIAN Y_hat = A^T (s X) A and its exact Jacobian with respect to the half filter c.
s = spec.scale;
h = hc_half_to_full(spec, c);
[r, cc] = size(X);
R = s * r; C = s * cc;
Ar = hc_analysis_matrix(h, R, s); Ac = hc_analysis_matrix(h, C, s);
Xs = s * X;
P = Xs * Ac;               % r x C
Q = Ar' * Xs;              % R x c
Yh = full(Ar' * P);
J = zeros(R * C, spec.M);
for m = 1:spec.M
    e = zeros(spec.M, 1); e(m) = 1;
    hb = hc_half_to_full(spec, e);
    Bm = full(hc_analysis_matrix(hb, R, s)' * P + Q * hc_analysis_matrix(hb, C, s));
    J(:, m) = reshape(Bm', [], 1);
end
end
