#pragma once
#include <flotelle/mesh.h>

namespace flotelle {
class LaplacianMeshMotion final : public MeshMotion {
public:
  using BoundaryDisplacement = std::function<Vec3(Vec3 reference, double time)>;
  explicit LaplacianMeshMotion(BoundaryDisplacement displacement, Index iterations = 100,
                               double relaxation = 1);
  void move(Mesh &mesh, double time) override;

private:
  BoundaryDisplacement displacement_;
  Index iterations_;
  double relaxation_;
  double previous_time_ = 0;
};
}
