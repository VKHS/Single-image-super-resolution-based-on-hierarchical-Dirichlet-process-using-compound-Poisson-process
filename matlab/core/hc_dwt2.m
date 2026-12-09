function B = hc_dwt2(X, bank, scale)
%HC_DWT2 One-level s-band 2D-DWT -> cell B{i, j} = A_{f_i} X A_{f_j}^T (B{1,1} = LL).
[R, C] = size(X);
nb = numel(bank);
B = cell(nb, nb);
for j = 1:nb
    Xj = X * hc_analysis_matrix(bank{j}, C, scale)';
    for i = 1:nb
        B{i, j} = full(hc_analysis_matrix(bank{i}, R, scale) * Xj);
    end
end
end
