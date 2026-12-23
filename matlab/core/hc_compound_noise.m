function law = hc_compound_noise(key, param, sigma)
%HC_COMPOUND_NOISE Compound Poisson noise y = sum_{i<=N} D_i + N(0, sigma^2) with mean x (theory/stabilise.py).
%   hc_compound_noise('poisson', alpha)          marks of one size alpha (default 1)
%   hc_compound_noise('exponential', g)          Exp(g) marks: EMCCD register
%   hc_compound_noise('gaussian', [alpha sd])    the marks of the article
%   hc_compound_noise('borel', n)                afterpulse clusters
%   law.m: E D^k, k = 1..4;  law.a, law.a3: E D^2 / E D and E D^3 / E D;  law.offset: matched offset
%   c* = 7 a / 8 - a3 / (2 a) of the square-root transform (docs/11, Theorem 6).
if nargin < 2 || isempty(param), param = 1; end
if nargin < 3, sigma = 0; end
switch key
    case 'poisson'
        m = param .^ (1:4);
    case 'exponential'
        m = factorial(1:4) .* param .^ (1:4);
    case 'gaussian'
        u = param(1); v = param(2) ^ 2;
        m = [u, u ^ 2 + v, u ^ 3 + 3 * u * v, u ^ 4 + 6 * u ^ 2 * v + 3 * v ^ 2];
    case 'borel'
        n = param;
        c = [1 / (1 - n), n / (1 - n) ^ 3, n * (1 + 2 * n) / (1 - n) ^ 5, n * (1 + 8 * n + 6 * n ^ 2) / (1 - n) ^ 7];
        m = [c(1), c(2) + c(1) ^ 2, c(3) + 3 * c(2) * c(1) + c(1) ^ 3, ...
             c(4) + 4 * c(3) * c(1) + 3 * c(2) ^ 2 + 6 * c(2) * c(1) ^ 2 + c(1) ^ 4];
    otherwise
        error('hc:noise', 'unknown marks %s', key);
end
law = struct('key', key, 'param', param, 'sigma', sigma, 'm', m, 'a', m(2) / m(1), 'a3', m(3) / m(1));
law.offset = 0.875 * law.a - 0.5 * law.a3 / law.a;
end
