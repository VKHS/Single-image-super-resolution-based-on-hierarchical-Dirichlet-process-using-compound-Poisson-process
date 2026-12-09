function [alpha, gamma] = hc_sample_concentrations(alpha, gamma, counts, m)
%HC_SAMPLE_CONCENTRATIONS Auxiliary-variable updates of alpha and gamma (Teh et al. 2006), Gamma(1, 1) priors.
nr = sum(counts, 2);
mt = sum(m(:));
slw = 0; ss = 0;
for r = 1:numel(nr)
    if nr(r) > 0
        a = hc_rand_gamma(alpha + 1); b = hc_rand_gamma(nr(r));
        slw = slw + log(max(a / (a + b), 1e-300));
        ss = ss + (rand() < nr(r) / (nr(r) + alpha));
    end
end
alpha = hc_rand_gamma(max(1 + mt - ss, 1e-3)) / (1 - slw);
kbar = sum(sum(m, 1) > 0);
if mt > 0
    a = hc_rand_gamma(gamma + 1); b = hc_rand_gamma(mt);
    eta = a / (a + b);
    rate = 1 - log(max(eta, 1e-300));
    odds = kbar / (mt * rate);
    shape = 1 + kbar - (rand() >= odds / (1 + odds));
    gamma = hc_rand_gamma(max(shape, 1e-3)) / rate;
else
    gamma = hc_rand_gamma(1);
end
end
