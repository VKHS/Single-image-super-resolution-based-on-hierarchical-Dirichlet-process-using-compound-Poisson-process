function E = hc_noise_expect(law, g, x)
%HC_NOISE_EXPECT Expectations under a compound Poisson law of mean x (hc_compound_noise), from the law itself.
%   g(m, sd) is the expectation of the wanted function over N(m, sd^2) (the read noise and Gaussian marks);
%   the number of events is summed or integrated here.  Lattice marks: FFT of the characteristic function;
%   exponential marks: Bessel density; Gaussian marks: Poisson mixture (stabilise.CompoundNoise.expect_normal).
s = law.sigma;
E = zeros(size(x));
switch law.key
    case 'exponential'
        b = law.param; [t, w] = hc_legendre(400);
        for i = 1:numel(x)
            lam = x(i) / b; sd = sqrt(law.a * x(i));
            r0 = sqrt(max(x(i) - 11 * sd - 10 * b, 0)); r1 = sqrt(x(i) + 14 * sd + 40 * b);
            r = 0.5 * (r1 - r0) * t + 0.5 * (r1 + r0);
            z = 2 * r * sqrt(lam / b);
            p = 2 * sqrt(lam / b) * besseli(1, z, 1) .* exp(z - lam - r .^ 2 / b);
            E(i) = (0.5 * (r1 - r0) * w .* p)' * g(r .^ 2, s) + exp(-lam) * g(0, s);
        end
    case 'gaussian'
        al = law.param(1); v = law.param(2) ^ 2;
        for i = 1:numel(x)
            lam = x(i) / al; n = (0:floor(lam + 14 * sqrt(lam + 1) + 30) - 1)';
            p = exp(-lam + n * log(max(lam, 1e-300)) - gammaln(n + 1));
            E(i) = p' * g(al * n, sqrt(n * v + s ^ 2));
        end
    otherwise
        if strcmp(law.key, 'poisson'), unit = law.m(1); else, unit = 1; end
        xm = max(x(:));
        top = floor((xm + 14 * sqrt(law.a * xm + 1) + 60 * law.a) / unit) + 8;
        N = 2 ^ ceil(log2(2 * top));
        d = (0:N - 1)';
        if strcmp(law.key, 'poisson')
            f = double(d == 1);
        else
            b = law.param; f = exp(-b * d + (d - 1) .* log(max(b * d, 1e-300)) - gammaln(d + 1)); f(1) = 0;
        end
        phi = fft(f); F = g(unit * d, s);
        for i = 1:numel(x)
            p = max(real(ifft(exp(x(i) / law.m(1) * (phi - 1)))), 0);
            E(i) = F' * p / sum(p);
        end
end
end
