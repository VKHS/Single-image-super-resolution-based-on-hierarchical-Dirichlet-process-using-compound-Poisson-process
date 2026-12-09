function g = hc_rand_gamma(a)
%HC_RAND_GAMMA Gamma(a, 1) draws for an array of shapes a (Marsaglia-Tsang; base MATLAB only).
g = zeros(size(a));
for i = 1:numel(a)
    ai = a(i);
    boost = 1;
    if ai < 1
        boost = rand() ^ (1 / ai);
        ai = ai + 1;
    end
    d = ai - 1 / 3;
    c = 1 / sqrt(9 * d);
    while true
        x = randn();
        v = (1 + c * x) ^ 3;
        if v <= 0, continue; end
        u = rand();
        if log(u) < 0.5 * x ^ 2 + d - d * v + d * log(v)
            g(i) = d * v * boost;
            break;
        end
    end
end
end
