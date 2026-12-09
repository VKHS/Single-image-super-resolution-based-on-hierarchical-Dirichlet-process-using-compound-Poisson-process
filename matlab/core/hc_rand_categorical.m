function k = hc_rand_categorical(logp)
%HC_RAND_CATEGORICAL One draw per row of a matrix of log-probabilities.
p = exp(logp - max(logp, [], 2));
c = cumsum(p, 2);
u = rand(size(p, 1), 1) .* c(:, end);
k = min(sum(c < u, 2) + 1, size(p, 2));
end
