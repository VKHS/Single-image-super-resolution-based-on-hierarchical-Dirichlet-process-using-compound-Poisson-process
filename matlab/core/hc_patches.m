function Z = hc_patches(C, P)
%HC_PATCHES Mean-removed P x P neighbourhood of every pixel (symmetric border), rows in row-major order.
[R, Cc] = size(C);
ri = [P:-1:1, 1:R, R:-1:R - P + 1];
ci = [P:-1:1, 1:Cc, Cc:-1:Cc - P + 1];
Cp = C(ri, ci);
off = (0:P-1) - floor(P / 2);
Z = zeros(R * Cc, P * P);
q = 0;
for dy = off
    for dx = off
        q = q + 1;
        Wn = Cp(P + dy + (1:R), P + dx + (1:Cc));
        Z(:, q) = reshape(Wn', [], 1);
    end
end
Z = Z - mean(Z, 2);
end
