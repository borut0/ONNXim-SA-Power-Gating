#include "ramulator2.hh"

#include "base/base.h"
#include "base/config.h"
#include "base/request.h"
#include "frontend/frontend.h"
#include "memory_system/memory_system.h"

namespace NDPSim {


void Ramulator2::init() {
  cycle_count = 0;
  num_reads = 0;
  num_writes = 0;
  num_reqs = 0;
  tot_reads = 0;
  tot_writes = 0;
  YAML::Node config =
      Ramulator::Config::parse_config_file(config_path, {});
  ramulator2_frontend = Ramulator::Factory::create_frontend(config);
  ramulator2_memorysystem = Ramulator::Factory::create_memory_system(config);
  ramulator2_frontend->connect_memory_system(ramulator2_memorysystem);
  ramulator2_memorysystem->connect_frontend(ramulator2_frontend);
  const YAML::Node& ifce_config = config["MemorySystem"]["DRAM"];
  std::string impl_name = ifce_config["impl"].as<std::string>("");
  std_name = impl_name + "-CH_" + std::to_string(memory_id);
}

bool Ramulator2::full() const {
  return request_queue.size() >= 256;
}

void Ramulator2::push(mem_fetch* mf) {
  request_queue.push(mf);
}

mem_fetch* Ramulator2::return_queue_top() const {
  if(return_queue.empty()) return NULL;
  return return_queue.front();
}

mem_fetch* Ramulator2::return_queue_pop() {
  mem_fetch* mf = return_queue.front();
  return_queue.pop();
  return mf;
}

void Ramulator2::finish() {
  ramulator2_frontend->finalize();
  ramulator2_memorysystem->finalize();
  if(memory_id == 0) {
    spdlog::info("{}: avg BW utilization {}% ({} reads, {} writes)", std_name,
                (tot_reads + tot_writes) * 100 * nbl / (cycle_count), tot_reads,
                tot_writes);
  }
  else {
    spdlog::debug("{}: avg BW utilization {}% ({} reads, {} writes)", std_name,
                (tot_reads + tot_writes) * 100 * nbl / (cycle_count), tot_reads,
                tot_writes);
  }
  num_reads = 0;
  num_writes = 0;
}

void Ramulator2::cycle() {
  const bool request_queue_empty_before = request_queue.empty();
  const bool return_queue_empty_before = return_queue.empty();
  const Ramulator::DRAMQuiescenceStatus before =
      ramulator2_memorysystem->get_quiescence_status();
  if (!request_queue.empty()) {
    mem_fetch* mf = request_queue.front();
    auto callback = [this, mf](Ramulator::Request& req) {
      if (req.type_id == Ramulator::Request::Type::Read) {
        num_reads++;
        tot_reads++;
      } else {
        num_writes++;
        tot_writes++;
      }
      mf->set_reply();
      return_queue.push(mf);
    };
    bool success = ramulator2_frontend->receive_external_requests(
        mf->is_write() ? 1 : 0, mf->addr, 0, callback);
    if(success)
      request_queue.pop();
  }
  ramulator2_memorysystem->tick();
  const Ramulator::DRAMQuiescenceStatus after =
      ramulator2_memorysystem->get_quiescence_status();
  last_quiescence.observable = before.observable && after.observable;
  last_quiescence.wrapper_request_queue_empty =
      request_queue_empty_before && request_queue.empty();
  last_quiescence.wrapper_return_queue_empty =
      return_queue_empty_before && return_queue.empty();
  last_quiescence.controller_queues_empty =
      before.structurally_quiescent() && after.structurally_quiescent();
  last_quiescence.command_issued_this_cycle =
      after.command_issued_this_cycle;
  last_quiescence.data_transfer_this_cycle =
      after.data_transfer_this_cycle;
  last_quiescence.maintenance_activity_this_cycle =
      after.maintenance_activity_this_cycle;
  if(log_interval > 0 && cycle_count % log_interval == 0) {
    if(memory_id == 0)
      spdlog::info("{}: BW utilization {}% ({} reads, {} writes)",
                  std_name,
                  (num_reads + num_writes) * 100 *nbl / (log_interval),
                  num_reads, num_writes);
    else
      spdlog::debug("{}: BW utilization {}% ({} reads, {} writes)",
                  std_name,
                  (num_reads + num_writes) * 100 *nbl / (log_interval),
                  num_reads, num_writes);
    num_reads = 0;
    num_writes = 0;
  }
  cycle_count++;
}

void Ramulator2::print(FILE* fp) {
  finish();
}

}  // namespace NDPSim
