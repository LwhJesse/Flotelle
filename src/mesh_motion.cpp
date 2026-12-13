#include <flotelle/mesh_motion.h>

namespace flotelle {
LaplacianMeshMotion::LaplacianMeshMotion(BoundaryDisplacement displacement, Index iterations,
                                         double relaxation)
    : displacement_(std::move(displacement)), iterations_(iterations), relaxation_(relaxation) {
  if (!displacement_ || iterations_ == 0 || !(relaxation_ > 0 && relaxation_ <= 1))
    throw Error("invalid mesh motion configuration");
}
void LaplacianMeshMotion::move(Mesh &mesh, double time) {
  if (!std::isfinite(time) || time <= previous_time_)
    throw Error("mesh motion time must increase");
  mesh.validate();
  const auto old_points = mesh.points;
  std::vector<bool> boundary(mesh.points.size(), false);
  for (const auto &face : mesh.faces)
    if (!face.neighbor && !face.periodic_partner)
      for (Index vertex : face.vertices)
        boundary[vertex] = true;
  std::vector<std::vector<Index>> adjacent(mesh.points.size());
  for (const auto &edge : mesh.edges) {
    adjacent[edge.vertices[0]].push_back(edge.vertices[1]);
    adjacent[edge.vertices[1]].push_back(edge.vertices[0]);
  }
  for (Index vertex = 0; vertex < mesh.points.size(); ++vertex)
    if (boundary[vertex])
      mesh.points[vertex].current =
          mesh.points[vertex].reference + displacement_(mesh.points[vertex].reference, time);
  std::vector<Vec3> next(mesh.points.size());
  for (Index iteration = 0; iteration < iterations_; ++iteration) {
    for (Index vertex = 0; vertex < mesh.points.size(); ++vertex) {
      next[vertex] = mesh.points[vertex].current;
      if (boundary[vertex] || adjacent[vertex].empty())
        continue;
      Vec3 average{};
      for (Index neighbor : adjacent[vertex])
        average = average + mesh.points[neighbor].current;
      average = average / static_cast<double>(adjacent[vertex].size());
      next[vertex] = (1 - relaxation_) * next[vertex] + relaxation_ * average;
    }
    for (Index vertex = 0; vertex < mesh.points.size(); ++vertex)
      mesh.points[vertex].current = next[vertex];
  }
  double step = time - previous_time_;
  for (Index vertex = 0; vertex < mesh.points.size(); ++vertex)
    mesh.points[vertex].velocity = (mesh.points[vertex].current - old_points[vertex].current) / step;
  try {
    mesh.rebuild_geometry();
  } catch (...) {
    mesh.points = old_points;
    mesh.rebuild_geometry();
    throw;
  }
  previous_time_ = time;
}
}
