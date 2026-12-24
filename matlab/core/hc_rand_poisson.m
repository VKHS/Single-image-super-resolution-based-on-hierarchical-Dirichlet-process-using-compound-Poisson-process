function n = hc_rand_poisson(lam)
%HC_RAND_POISSON Poisson draws of any mean: inversion (< 30), Hoermann's PTRS, normal limit (> 1e9).
n = zeros(size(lam));
for i = 1:numel(lam)
    L = lam(i);
    if ~(L > 0)
        n(i) = 0;
    elseif L < 30
        p = exp(-L); F = p; k = 0; u = rand();
        while u > F && k < 1000
            k = k + 1; p = p * L / k; F = F + p;
        end
        n(i) = k;
    elseif L > 1e9                                   % with the correction for the skewness
        z = randn();
        n(i) = floor(L + sqrt(L) * z + (z ^ 2 - 1) / 6 + 0.5);
    else
        s = sqrt(L); b = 0.931 + 2.53 * s; a = -0.059 + 0.02483 * b;
        inva = 1.1239 + 1.1328 / (b - 3.4); vr = 0.9277 - 3.6224 / (b - 2);
        while true
            U = rand() - 0.5; V = rand(); us = 0.5 - abs(U);
            k = floor((2 * a / us + b) * U + L + 0.43);
            if us >= 0.07 && V <= vr, break; end
            if k < 0 || (us < 0.013 && V > us), continue; end
            if log(V) + log(inva) - log(a / us ^ 2 + b) <= -L + k * log(L) - gammaln(k + 1), break; end
        end
        n(i) = k;
    end
end
end
