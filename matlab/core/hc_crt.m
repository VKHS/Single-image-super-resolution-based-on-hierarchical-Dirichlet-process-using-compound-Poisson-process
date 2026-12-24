function m = hc_crt(counts, conc)
%HC_CRT Chinese-restaurant-table counts m ~ CRT(n, c) (exact for 2000 customers, Poisson tail beyond).
%   The tail needs psi(c + n) for n that can be huge (the tables of a state with a tiny weight).  psi of Octave
%   adds 1/k up to n; the asymptotic series is exact to 1e-15 from 2000 on.
m = zeros(size(counts));
conc = conc .* ones(size(counts));
psi_large = @(x) log(x) - 1 / (2 * x) - 1 / (12 * x ^ 2);
for i = 1:numel(counts)
    n = counts(i); c = max(conc(i), 1e-12);
    ne = min(n, 2000);
    if ne > 0
        m(i) = sum(rand(1, ne) < c ./ (c + (0:ne-1)));
    end
    if n > 2000
        m(i) = m(i) + hc_rand_poisson(c * (psi_large(c + n) - psi_large(c + 2000)));
    end
end
end
