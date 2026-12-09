function [Lc, logp, logS, Bstar, B] = hc_hdpcpp_backward(st, ell)
%HC_HDPCPP_BACKWARD Messages of the explicit-duration (compound Poisson) model.
%   Bstar(t, k) = log p(y_{t:T} | a segment in state k starts at node t)
%   B(t, k)     = log p(y_{t:T} | the previous segment was in state k)   (B(T+1, :) = 0)
[T, K] = size(ell);
Lc = [zeros(1, K); cumsum(ell, 1)];
[logp, logS] = hc_hdpcpp_durations(st, T);
logPi = log(hc_hdpcpp_transitions(st));
B = zeros(T + 1, K);
Bstar = -inf(T, K);
for t = T:-1:1
    D = T - t + 1;
    dur = logp(2:D + 1, :);
    dur(D, :) = logS(D + 1, :);
    a = dur + (Lc(t + 1:T + 1, :) - Lc(t, :)) + B(t + 1:T + 1, :);
    mx = max(a, [], 1); mx(~isfinite(mx)) = 0;
    Bstar(t, :) = log(sum(exp(a - mx), 1)) + mx;
    if t > 1
        a = logPi + Bstar(t, :);
        mx = max(a, [], 2); mx(~isfinite(mx)) = 0;
        B(t, :) = (log(sum(exp(a - mx), 2)) + mx)';
    end
end
end
