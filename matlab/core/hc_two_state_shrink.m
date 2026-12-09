function w = hc_two_state_shrink(c, sn2)
%HC_TWO_STATE_SHRINK Posterior mean under the two-state (red / blue) mixture of Eq. (2), fitted by EM.
c2 = c(:) .^ 2;
tot = max(mean(c2), sn2 * 1.01);
p = 0.3; s2r = max(0.1 * (tot - sn2), 1e-6); s2b = max(2 * (tot - sn2), 1e-4);
for it = 1:30
    vr = s2r + sn2; vb = s2b + sn2;
    rb = posterior_blue(c2, p, vr, vb);
    p = min(max(mean(rb), 1e-4), 1 - 1e-4);
    s2b = max(sum(rb .* c2) / max(sum(rb), 1e-12) - sn2, 1e-6);
    s2r = max(sum((1 - rb) .* c2) / max(sum(1 - rb), 1e-12) - sn2, 0);
    if s2r > s2b
        tmp = s2r; s2r = s2b; s2b = tmp; p = 1 - p;
    end
end
vr = s2r + sn2; vb = s2b + sn2;
rb = reshape(posterior_blue(c(:) .^ 2, p, vr, vb), size(c));
w = (rb * s2b / vb + (1 - rb) * s2r / vr) .* c;
end

function rb = posterior_blue(c2, p, vr, vb)
lr = log(1 - p) - 0.5 * log(vr) - 0.5 * c2 / vr;
lb = log(p) - 0.5 * log(vb) - 0.5 * c2 / vb;
m = max(lr, lb);
rb = exp(lb - m) ./ (exp(lr - m) + exp(lb - m));
end
