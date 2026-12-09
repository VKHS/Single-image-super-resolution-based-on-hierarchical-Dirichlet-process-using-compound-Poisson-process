function run_all_tests()
%RUN_ALL_TESTS Parity with Python (golden vectors) and the smoke test.
here = fileparts(mfilename('fullpath'));
addpath(fullfile(fileparts(here), 'core'), here);
t0 = tic;
test_parity();
smoke_test();
fprintf('all MATLAB tests passed (%.1f s)\n', toc(t0));
end
