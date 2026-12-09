function m = hc_crt(counts, conc)
%HC_CRT Chinese-restaurant-table counts m ~ CRT(n, c) (exact for 2000 customers, Poisson tail beyond).
m = zeros(size(counts));
conc = conc .* ones(size(counts));
for i = 1:numel(counts)
    n = counts(i); c = max(conc(i), 1e-12);
    ne = min(n, 2000);
    if ne > 0
        m(i) = sum(rand(1, ne) < c ./ (c + (0:ne-1)));
    end
    if n > 2000
        m(i) = m(i) + hc_rand_poisson(c * (psi(c + n) - psi(c + 2000)));
    end
end
end
