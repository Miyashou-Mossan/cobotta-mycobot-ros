#include <vector>

#define IKFAST_HAS_LIBRARY
#include "ikfast.h"

extern "C" {

int cobotta_fold_ikfast_num_joints() { return GetNumJoints(); }

int cobotta_fold_ikfast_num_free_parameters() {
  return GetNumFreeParameters();
}

int cobotta_fold_ikfast_solve(const double* translation,
                              const double* rotation,
                              double* output,
                              int capacity_solutions) {
  if (!translation || !rotation || !output || capacity_solutions < 0) {
    return -1;
  }

  ikfast::IkSolutionList<IkReal> solutions;
  const bool ok = ComputeIk(translation, rotation, nullptr, solutions);
  const int count = static_cast<int>(solutions.GetNumSolutions());

  if (!ok && count != 0) {
    return -2;
  }
  if (count > capacity_solutions) {
    return -count;
  }

  for (int i = 0; i < count; ++i) {
    const auto& solution = solutions.GetSolution(i);
    std::vector<IkReal> free_values(solution.GetFree().size());
    solution.GetSolution(output + 6 * i,
                         free_values.empty() ? nullptr : free_values.data());
  }

  return count;
}

int cobotta_fold_ikfast_fk(const double* joints,
                           double* translation,
                           double* rotation) {
  if (!joints || !translation || !rotation) {
    return -1;
  }

  ComputeFk(joints, translation, rotation);
  return 0;
}

}  // extern "C"
