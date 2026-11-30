classdef tGetSse < matlab.unittest.TestCase
    % Tests for get_sse.m: ssy - c qf, bounded below by (1 - c) ssy

    methods (TestClassSetup)
        function addProjectRootToPath(tc)
            projectRoot = fileparts(fileparts(mfilename('fullpath')));
            tc.applyFixture(matlab.unittest.fixtures.PathFixture(projectRoot));
        end
    end

    methods (Test)
        function plainSubtractionWhenWellPosed(tc)
            tc.verifyEqual(get_sse(10, 0.9, 6), 10 - 0.9 * 6);
            tc.verifyEqual(get_sse(10, 0.5, 0), 10);
        end

        function boundReplacesCancellation(tc)
            % qf a few rounding errors above ssy, c within 1e-15 of 1: the plain
            % subtraction is negative; the bound (1 - c) ssy is not.
            ssy = 6.2;
            c = 1 - 1e-15;
            qf = ssy * (1 + 4e-15);
            tc.verifyLessThan(ssy - c * qf, 0);
            tc.verifyEqual(get_sse(ssy, c, qf), (1 - c) * ssy);
            tc.verifyGreaterThan(get_sse(ssy, c, qf), 0);
        end
    end
end
