// SPDX-License-Identifier: MIT
#include <flotelle/io.h>
#include <flotelle/parallel.h>
#include <flotelle/transport.h>
#ifdef FLOTELLE_USE_HDF5
#include <hdf5.h>
#endif
using namespace flotelle;
void check(bool valid) {
  if (!valid)
    throw Error("archive check failed");
}
#ifdef FLOTELLE_USE_HDF5
void swap_fixture(const std::string &path, bool corrupt) {
  auto file = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
  for (auto name : {"state", "previous_state", "points", "time_and_previous_dt", "flotelle_metadata",
                    "field_0", "field_1", "partition_volumes"}) {
    bool meta = std::string_view(name) == "flotelle_metadata";
    auto dataset = H5Dopen2(file, name, H5P_DEFAULT), space = H5Dget_space(dataset);
    auto type = meta ? H5T_STD_U64BE : H5T_IEEE_F64BE;
    std::vector<unsigned char> bytes(8 * H5Sget_simple_extent_npoints(space));
    check(H5Dread(dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, bytes.data()) >= 0);
    if (meta && corrupt)
      bytes[7] = 255;
    check(H5Dclose(dataset) >= 0 && H5Ldelete(file, name, H5P_DEFAULT) >= 0);
    dataset = H5Dcreate2(file, name, type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    check(H5Dwrite(dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, bytes.data()) >= 0);
    check(H5Dclose(dataset) >= 0 && H5Sclose(space) >= 0);
  }
  check(H5Fclose(file) >= 0);
}
#endif
void exercise(const Runtime &rt, Index nz) {
  auto mesh = Mesh::cartesian(8, 2, nz);
  mesh.pair_periodic("xmin", "xmax", {1, 0, 0});
  auto partition = partition_mesh(mesh, balanced_owners(mesh, rt.size()), rt.rank(), rt.size(), 1);
  Checkpoint cp{partition.local};
  NodalLayout layout(cp.mesh, std::vector<int>(cp.mesh.cells.size(), 3));
  auto field = layout.field("u", FieldRole::primary, 1, 2);
  cp.identity = {{"rank", std::to_string(rt.rank())},
                 {"size", std::to_string(rt.size())},
                 {"owned", std::to_string(partition.owned_cells)}};
  for (Index i = 0; i < partition.global_cell_ids.size(); ++i) {
    Index id = partition.global_cell_ids[i];
    cp.identity["cell" + std::to_string(i)] = std::to_string(id);
    for (Index j = 0; j < layout.element(i).size(); ++j) {
      double u = id + .125 * j;
      field.value(layout.index(i, j), 0) = u;
      field.value(layout.index(i, j), 0, 1) = u - .25;
      cp.state.push_back(u);
      cp.previous_state.push_back(u - .25);
    }
  }
  cp.steps = 3;
  cp.time = .75;
  cp.previous_dt = .25;
  cp.fields.add(std::make_unique<Field<>>(layout.order_field()));
  cp.fields.add(std::make_unique<Field<>>(std::move(field)));
  std::string prefix = "part-" + std::to_string(rt.size()) + "-" + std::to_string(rt.rank());
  auto verify = [&](const Checkpoint &copy) {
    check(cp.state == copy.state && cp.previous_state == copy.previous_state && cp.time == copy.time &&
          cp.previous_dt == copy.previous_dt && cp.steps == copy.steps && cp.identity == copy.identity);
    auto restored = NodalLayout::restore(copy.mesh, copy.fields);
    check(restored.size() == layout.size());
    check(copy.mesh.available_ghost_layers == partition.ghost_layers);
    for (Index i = 0; i < cp.mesh.cells.size(); ++i)
      check(cp.mesh.cells[i].volume == copy.mesh.cells.at(i).volume);
    for (Index i = 0; i < cp.mesh.faces.size(); ++i)
      check(cp.mesh.faces[i].periodic_partner == copy.mesh.faces.at(i).periodic_partner);
    check(std::ranges::equal(copy.fields.at("u").values(1), cp.previous_state));
  };
#ifdef FLOTELLE_USE_CGNS
  CgnsArchive cg;
  cg.write(prefix + ".cgns", cp);
  verify(cg.read(prefix + ".cgns"));
#endif
#ifdef FLOTELLE_USE_HDF5
  auto path = prefix + ".h5";
  Hdf5Archive h;
  h.write(path, cp);
  verify(h.read(path));
  swap_fixture(path, false);
  auto saved = h.read(path);
  verify(saved);
  swap_fixture(path, true);
  bool rejected = false;
  try {
    saved = h.read(path);
  } catch (const Error &) {
    rejected = true;
  }
  check(rejected);
  verify(saved);
#endif
  rt.barrier();
}
int main(int argc, char **argv) {
#ifdef FLOTELLE_USE_MPI
  if (argc > 1) {
    MpiSession session(&argc, &argv);
    exercise(MpiRuntime{}, 1);
    exercise(MpiRuntime{}, 2);
    return 0;
  }
#endif
  exercise(Runtime{}, 1);
  exercise(Runtime{}, 2);
}
