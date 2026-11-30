classdef tQfInfo < matlab.unittest.TestCase
    % Tests for qf_info.m

    methods (TestClassSetup)
        function addProjectRootToPath(tc)
            projectRoot = fileparts(fileparts(mfilename('fullpath')));
            tc.applyFixture(matlab.unittest.fixtures.PathFixture(projectRoot));
        end
    end

    methods (Test)
        function wellConditionedQuadraticForm(tc)
            rng(7);
            B = randn(30, 4);
            Bty = B' * randn(30, 1);
            BtB = B' * B;
            info = qf_info(BtB, Bty);

            tc.verifyTrue(info.fullrank);
            tc.verifyEqual(info.dim, 4);
            % qf = Bty' * (BtB \ Bty)
            tc.verifyEqual(info.qf, Bty' * (BtB \ Bty), 'RelTol', 1e-8);
            % least-squares estimate
            tc.verifyEqual(info.ls_est, BtB \ Bty, 'RelTol', 1e-8);
        end

        function choleskyFactorIsUpperTriangular(tc)
            rng(8);
            B = randn(20, 3);
            BtB = B' * B;
            Bty = B' * randn(20, 1);
            info = qf_info(BtB, Bty);

            R = info.chol;
            tc.verifyEqual(R' * R, BtB, 'RelTol', 1e-8);
            % upper triangular: lower part is zero
            tc.verifyEqual(tril(R, -1), zeros(3), 'AbsTol', 1e-10);
        end

        function nonPositiveDefiniteFails(tc)
            BtB = [1 2; 2 1];   % indefinite -> chol errors
            Bty = [1; 1];
            info = qf_info(BtB, Bty);
            tc.verifyFalse(info.fullrank);
            tc.verifyTrue(isnan(info.qf));
        end

        function nearlyCollinearGuardFails(tc)
            % Columns that are nearly collinear (scaled condition number
            % above 1e6) give fullrank = false, though chol succeeds.
            rng(10);
            x = randn(50, 1);
            B = [ones(50, 1), x, x + 1e-8 * randn(50, 1)];
            info = qf_info(B' * B, B' * randn(50, 1));
            tc.verifyFalse(info.fullrank);
            tc.verifyTrue(isnan(info.qf));
        end

        function badlyScaledColumnsPass(tc)
            % The check is scale-invariant: well-conditioned columns of very
            % different size are accepted (the old diagonal-ratio test
            % rejected diag([1, 1e8])).
            rng(11);
            B = randn(40, 3) .* [1, 1e4, 1e-3];
            Bty = B' * randn(40, 1);
            info = qf_info(B' * B, Bty);
            tc.verifyTrue(info.fullrank);
            tc.verifyEqual(info.ls_est, (B' * B) \ Bty, 'RelTol', 1e-6);
            tc.verifyTrue(qf_info(diag([1, 1e8]), [1; 1]).fullrank);
        end

        function getInvCholInvertsFactor(tc)
            rng(9);
            B = randn(15, 3);
            BtB = B' * B;
            Bty = B' * randn(15, 1);
            info = qf_info(BtB, Bty);
            info = info.get_inv_chol();
            tc.verifyEqual(info.inv_chol, info.chol \ eye(info.dim), 'RelTol', 1e-8);
            % chol * inv_chol == I
            tc.verifyEqual(info.chol * info.inv_chol, eye(3), 'AbsTol', 1e-8);
        end
    end
end
