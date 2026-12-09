function n = hc_rand_poisson(lam)
%HC_RAND_POISSON Poisson draws (inversion for lam < 30, normal approximation above).
n = zeros(size(lam));
for i = 1:numel(lam)
    L = lam(i);
    if L <= 0
        n(i) = 0;
    elseif L < 30
        p = exp(-L); F = p; k = 0; u = rand();
        while u > F && k < 1000
            k = k + 1; p = p * L / k; F = F + p;
        end
        n(i) = k;
    else
        n(i) = max(0, round(L + sqrt(L) * randn()));
    end
end
end
