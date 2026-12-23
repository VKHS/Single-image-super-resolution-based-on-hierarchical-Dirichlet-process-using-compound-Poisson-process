function rho = hc_validated_gains(model, X, gains)
%HC_VALIDATED_GAINS Gain of every detail band, measured on relations inside X where the answer is known (model.py).
%   'two-scales' (default, the method): least-squares gain <P, T> / <P, P> of the relation 2 -> 1, clipped to [0, 1].
%   'three-scales': an image that is blurred at full resolution looks sharper one octave lower, and its gain is
%   overestimated.  If the gain grows further in the relation 3 -> 2, it is extrapolated back with the factor
%   (r_21 / r_32)^(s^2) of docs/11, Theorem 19 (d), both gains pooled over the bands.
%   'calibrated': the gains of the method times model.gain_factor (hc_calibrate, Theorem 19 e).
if nargin < 3, gains = 'two-scales'; end
if ~any(strcmp(gains, {'two-scales', 'three-scales', 'calibrated'}))
    error('gains is two-scales, three-scales or calibrated');
end
s = model.scale;
[C1, q] = relation(model, X);
g = zeros(size(q, 1), 1);
ok = q(:, 2) > 0;
g(ok) = q(ok, 1) ./ q(ok, 2);
r = floor(size(C1) / s) * s;
if strcmp(gains, 'three-scales') && min(r) >= 8 * s
    [~, q2] = relation(model, C1(1:r(1), 1:r(2)));
    n1 = sum(q, 1);
    n2 = sum(q2, 1);
    if n1(1) > 0 && n2(1) > 0
        g = g * min(1, (n1(1) / n1(2)) / (n2(1) / n2(2))) ^ (s * s);
    end
end
rho = min(max(g, 0), 1);
if strcmp(gains, 'calibrated')
    if ~isfield(model, 'gain_factor'), error('this model has no gain factor: use hc_calibrate'); end
    rho = double(model.gain_factor) * rho;
end
end

function [C, q] = relation(model, X)
% LL band of X and, per detail band, <P, T> and <P, P> of the predicted and the true coefficients
s = model.scale;
C = hc_coarse_of(X, model.h, s);
T = hc_fit_detail_targets(X - hc_wzp(C, model.h, s), model.bank, s, 10);
P = hc_interscale_predict(model, C);
q = zeros(numel(P), 2);
for k = 1:numel(P)
    q(k, :) = [sum(P{k}(:) .* T{k}(:)), sum(P{k}(:) .^ 2)];
end
end
