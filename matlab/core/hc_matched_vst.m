function vst = hc_matched_vst(law, xmax, c)
%HC_MATCHED_VST Square-root transform with the offset matched to the marks and its exact unbiased inverse.
%   vst = hc_matched_vst(law) for a law of hc_compound_noise; xmax: largest tabulated mean (default 400);
%   c: offset (default the matched law.offset; 0.375 * law.a is the generalised Anscombe transform).
%   vst.forward(y), vst.mean(x) = E[f(Y) | x], vst.inverse(D); docs/11, Theorem 6 and theory/stabilise.py.
if nargin < 2 || isempty(xmax), xmax = 400; end
if nargin < 3, c = law.offset; end
a = law.a; b = law.sigma ^ 2 / a + c;
vst.c = c;
vst.forward = @(y) 2 / sqrt(a) * sqrt(max(y + b, 0));
[gx, gw] = hc_legendre(96);
vst.mean = @(x) hc_noise_expect(law, @(m, sd) mean_normal(m, sd, a, b, gx, gw), x);
asym = @(D) 0.25 * a * D .^ 2 + 0.25 * a - b;            % asymptotically unbiased inverse
t = linspace(0, 1, 41);
x = a * [t(1:end - 1), exp(linspace(0, log(max(xmax / a, 2)), 260))];
Ef = vst.mean(x);
vst.x = x; vst.Ef = Ef;
corr = x - asym(Ef);
vst.inverse = @(D) inv_table(D, Ef, corr, asym);
end

function x = inv_table(D, Ef, corr, asym)
c = interp1(Ef, corr, min(max(D, Ef(1)), Ef(end)));
x = max(asym(D) + c, 0);
x(D <= Ef(1)) = 0;
end

function v = mean_normal(m, sd, a, b, gx, gw)            % E f(Y), Y ~ N(m, sd^2)
sd = sd .* ones(size(m));
v = 2 / sqrt(a) * sqrt(max(m + b, 0));
k = sd > 0;
if any(k)
    z = (m(k) + b) ./ sd(k);                             % E sqrt((z + xi)_+) = int 2 r^2 phi(r^2 - z) dr
    lo = sqrt(max(z - 9, 0)); hi = sqrt(max(z + 9, 0));
    r = 0.5 * (hi + lo) + 0.5 * (hi - lo) * gx';
    v(k) = 2 / sqrt(a) * sqrt(sd(k)) .* (((hi - lo) .* r .^ 2 .* exp(-0.5 * (r .^ 2 - z) .^ 2)) * gw) / sqrt(2 * pi);
end
end
