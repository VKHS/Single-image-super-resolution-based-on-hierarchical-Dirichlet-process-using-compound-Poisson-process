function [lab, cent] = hc_kmeanspp(F, k, iters)
%HC_KMEANSPP k-means++ seeding followed by Lloyd iterations (base MATLAB).
if nargin < 3, iters = 10; end
N = size(F, 1);
cent = F(randi(N), :);
d2 = sum((F - cent) .^ 2, 2);
for q = 2:k
    c = cumsum(d2); i = find(c >= rand() * c(end), 1);
    cent(q, :) = F(i, :);
    d2 = min(d2, sum((F - cent(q, :)) .^ 2, 2));
end
for it = 1:iters
    D = sum(F .^ 2, 2) - 2 * F * cent' + sum(cent .^ 2, 2)';
    [~, lab] = min(D, [], 2);
    for q = 1:k
        if any(lab == q), cent(q, :) = mean(F(lab == q, :), 1); end
    end
end
D = sum(F .^ 2, 2) - 2 * F * cent' + sum(cent .^ 2, 2)';
[~, lab] = min(D, [], 2);
end
