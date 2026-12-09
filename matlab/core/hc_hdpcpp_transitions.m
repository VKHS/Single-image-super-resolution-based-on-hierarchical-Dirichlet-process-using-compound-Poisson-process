function Pi = hc_hdpcpp_transitions(st)
%HC_HDPCPP_TRANSITIONS Transition matrix between segments: pibar without self-transitions, renormalised.
K = size(st.pibar, 1);
Pi = st.pibar .* (1 - eye(K));
s = sum(Pi, 2);
Pi(s > 0, :) = Pi(s > 0, :) ./ s(s > 0);
Pi(s <= 0, :) = repmat((1 - eye(1, K)) / max(K - 1, 1), sum(s <= 0), 1);
end
