function g = hc_rand_gamma(a)
%HC_RAND_GAMMA Gamma(a, 1) draws for an array of shapes a (Marsaglia-Tsang; base MATLAB only).
%   For a > 1e9 the proposal is taken without the test, which would reject one in 36 a and whose
%   result would depend on rounding (docs/04, Sect. 4.4).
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
        if d > 1e9 || log(u) < 0.5 * x ^ 2 + d - d * v + d * log(v)
            g(i) = d * v * boost;
            break;
        end
    end
end
end
