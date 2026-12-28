// What each metric is called, what it shows and how NetLab gets it. The ids of NetLab's own readings are those of its
// reports. A share of cases or of traffic that a report chooses is an argument, so that no text claims another one.
const percent = share => `${Number((share * 100).toFixed(6))}%`;
const levels = { bw_at: 0.99, cost_reliable: 0.99, power_reliable: 0.99, stretch: 0.99, case_stretch: 0.99 };

export const notRecorded = "Not recorded";

const list = {
  loss_probability: () => ["Loss probability", "How likely it is that failures lead to lost traffic.",
    "The weights of the cases that lose traffic are added up and divided by the weight of all cases, also of the one in which nothing failed. The weight of a case is its probability, or the number of times it was drawn."],
  lost_volume_ratio: () => ["Lost traffic", "The share of offered traffic that is not delivered, over all cases.",
    "The lost traffic and the offered traffic of each case are multiplied by its weight and added up, and one sum is divided by the other. The weight is the probability of the case, or the number of times it was drawn."],
  case_loss: () => ["Lost traffic in one case", "The share of offered traffic that is not delivered in this case.",
    "Offered traffic minus delivered traffic, divided by offered traffic."],
  loss_healthy: () => ["Lost traffic without failures", "The share of offered traffic that is lost when nothing has failed.",
    "Offered traffic minus delivered traffic, divided by offered traffic, in the case without failures."],
  loss_before_event: () => ["Lost traffic before the event", "The share of offered traffic that is lost in the network that the event finds.",
    "Lost traffic is divided by offered traffic just before the event. Earlier failures and maintenance are still there."],
  loss_outages: () => ["Lost traffic with outages only", "The share of offered traffic that is lost at the same time without this failure. The outages of the question are still there.",
    "Lost traffic is divided by offered traffic in the run without this failure, at the end of the same period."],
  loss_works: () => ["Lost traffic with maintenance only", "The share of offered traffic that is lost at the same time without this failure. The maintenance of the question is still there.",
    "Lost traffic is divided by offered traffic in the run without this failure, at the end of the same period."],
  loss_outages_works: () => ["Lost traffic with outages and maintenance only", "The share of offered traffic that is lost at the same time without this failure. The outages and maintenance of the question are still there.",
    "Lost traffic is divided by offered traffic in the run without this failure, at the end of the same period."],
  loss_mean_demand: () => ["Lost traffic at mean demand", "The share of offered traffic that is lost when every demand has its mean and nothing has failed.",
    "Offered traffic minus delivered traffic, divided by offered traffic, in the case that is not a draw."],
  bw_at: share => [`Bandwidth at ${share} (BW@${share})`, `At least ${share} of cases deliver this share of the failure-free delivery or more.`,
    "The delivery of each case is divided by the delivery without failures and capped at 100%. Then the cases are ranked."],
  bac_area: () => ["Average available bandwidth (BAC area)", "The average share of the failure-free delivery that the cases still deliver.",
    "The delivery of each case is divided by the delivery without failures, capped at 100% and averaged over all cases."],
  availability: () => ["Available bandwidth", "How much of the failure-free delivery is left, by the share of cases that deliver at least that much.",
    "The line is the median of the seeds, and the band is their range. The rare cases at the end of the scale get more room."],
  lost_capacity: () => ["Not enough capacity", "Lost traffic that has a path to its destination but does not fit on the links.",
    "What each demand loses for this cause is added up."],
  lost_path: () => ["No path", "Lost traffic that has no path left to its destination.",
    "What each demand loses for this cause is added up. Study divides it by all lost traffic."],
  excused: () => ["Traffic of failed nodes", "Traffic that is not counted as lost because all its sources or all its destinations have failed.",
    "It is taken out of the offered traffic before the loss is calculated."],
  cause_share: () => ["Share of lost traffic", "The part of all lost traffic in whose cases this failure or this place is involved.",
    "The whole loss of a case counts for each failure in it. So the rows can add up to more than the total."],
  sole: () => ["Sole cause", "The part of the loss in which no other failed element is involved.",
    "Being involved is not a proof of cause."],
  loss_before: () => ["Lost traffic during convergence", "The largest share of traffic lost at any moment between the failure and the end of convergence.",
    "Lost traffic is divided by offered traffic in each interval of the simulation, and the largest value is taken."],
  loss_after: () => ["Lost traffic after convergence", "The share of traffic that is still lost once routes have stopped changing.",
    "Lost traffic is divided by offered traffic in the last interval of the simulation, or in the placement of that case."],
  loss_simulated: () => ["Lost traffic at simulation end", "The share of traffic that is lost when the simulation ends, if routes have stopped changing by then.",
    "Lost traffic is divided by offered traffic in the last interval of the simulation. It can differ from the loss of the placement when the demand changes with time."],
  loss_at_end: () => ["Final loss, even without convergence", "The share of offered traffic lost in the last recorded interval, whether or not routes had converged.",
    "Lost traffic is divided by offered traffic in the interval ending when the run stopped."],
  convergence: () => ["Convergence time", "The time from a failure or a repair until routes stop changing.",
    "With many events the time counts from the event that found the routes at rest. Events that come before they rest again belong to it."],
  recovery: () => ["Recovery time", "The time from the failure until the traffic of this demand has a working route again.",
    "It ends with the last interval in which this traffic is lost to a failed element, a loop or a missing route. What a full link drops is not counted."],
  lost_volume: () => ["Lost volume", "The amount of traffic lost during the simulated time.",
    "The lost rate is multiplied by the time it lasts and added up over the simulation."],
  run_loss: () => ["Lost traffic in a run", "The share of the traffic offered during the whole run that is not delivered.",
    "The lost volume is divided by the offered volume."],
  loss_time: () => ["Time with loss", "How long the network lost any traffic during the run.",
    "The intervals in which the lost rate is above zero are added up."],
  lost_by: () => ["Lost volume by", "What is lost while a failed element is involved, or by the traffic of an AS, a node or a demand.",
    "During convergence a loss counts for the elements whose failure or repair started it, and for those already down if traffic was lost before. After convergence it counts for all elements that are down. Traffic between two nodes counts for both. So the rows can add up to more than the total."],
  utilization: () => ["Highest link utilization", "The load of the fullest link, as a share of its capacity.",
    "The traffic on each link direction is divided by the capacity that is left after the failure, and the largest value is taken."],
  alpha_star: () => ["Traffic growth limit (alpha_star)", "How many times the traffic in the model can be multiplied before the network without failures loses any.",
    "NetLab searches for the largest multiple of all demands that is still delivered in full, to the precision set in the model."],
  max_scale_factor: () => ["Maximum traffic with failures", "How many times the traffic can be multiplied before the worst failure case loses any.",
    "NetLab runs the same search in every case and takes the smallest result."],
  boundary: () => ["Tightest links", "These links join two parts of the network. Of the groups that NetLab found, this one has the least room for more traffic.",
    "The capacity of the links is divided by the traffic that has to cross them. Traffic can stop growing earlier for another reason, for example because it is split equally over several paths."],
  stretch: share => [`Path stretch (p${share.slice(0, -1)})`, `How many times longer than the shortest path the traffic goes: ${share} of the traffic of a case stays within this value.`,
    "The routing cost of a path is divided by the lowest cost for that pair without failures. Over the cases NetLab takes the median. The cost is the routing metric and not a time."],
  case_stretch: share => [`Path stretch (p${share.slice(0, -1)})`, `How many times longer than the shortest path the traffic goes: ${share} of the traffic of the case stays within this value.`,
    "The routing cost of a path is divided by the lowest cost for that pair without failures. The cost is the routing metric and not a time."],
  best_path_share: () => ["Shortest path share (best_path_share)", "The share of delivered traffic that uses a path of the lowest cost.",
    "The cost of a path is compared with the lowest cost for that pair without failures. Over the cases NetLab takes the median."],
  cost_all: () => ["Total cost", "The price of all routers and optics in the network.",
    "The number of each part is multiplied by its price, and the products are added up."],
  power_all: () => ["Total power", "The power of all routers and optics in the network.",
    "The number of each part is multiplied by its power, and the products are added up."],
  cost: () => ["Cost per delivered traffic", "The equipment price for each unit of traffic that the network delivers without failures.",
    "The price of all equipment is divided by the traffic delivered without failures. With several traffic patterns, the median is shown."],
  power: () => ["Power per delivered traffic", "The equipment power for each unit of traffic that the network delivers without failures.",
    "The power of all equipment is divided by the traffic delivered without failures. With several traffic patterns, the median is shown."],
  cost_reliable: share => [`Cost per BW@${share}`, `The equipment price for each unit of traffic that at least ${share} of cases still deliver.`,
    `Cost per delivered traffic is divided by the bandwidth at ${share}.`],
  power_reliable: share => [`Power per BW@${share}`, `The equipment power for each unit of traffic that at least ${share} of cases still deliver.`,
    `Power per delivered traffic is divided by the bandwidth at ${share}.`],
  violation_rate: () => ["Cases over the limit", "How likely it is that failures break a limit set in the model.",
    "The weights of the cases that break at least one limit are added up and divided by the weight of all cases. The weight of a case is its probability, or the number of times it was drawn."],
  unhealthy: () => ["Time with a fault", "How long at least one group of nodes or links broke its health policy.",
    "The periods with a fault are added up, overlapping ones count once, and the runs are averaged."],
  drained: () => ["Time out of service", "How long automation kept at least one faulty node or link out of service.",
    "These periods are added up, overlapping ones count once, and the runs are averaged."],
  work_finish: () => ["Planned maintenance", "Whether all planned maintenance was over by the time in Finish by, and how long before or after it.",
    "NetLab takes the end of the last task. Work that was still open when the simulation ended, or a campaign that was closed, misses the deadline."],
  work_in_time: () => ["Maintenance done in time", "In what share of the runs all planned maintenance was over by the time in Finish by.",
    "Each run counts with its weight. A run that stopped before the deadline can go either way, and then the share is a range."],
  done: () => ["Finished maintenance tasks", "How many planned tasks were finished during the simulated time.",
    "The finished tasks of each run are counted, and the runs are averaged."],
};

/** Of a reading of a placement whose failure also has a simulation. `changes` is null if nobody knows whether that one ends with other traffic. */
export const placedTraffic = changes => `This is the placement with the traffic that is offered when the failure begins.${changes ? " In the simulation the traffic changes later." : ""}`;

/** The texts of one metric: { id, name, shows, computed }. Some need the share that the report has chosen. */
export function metricText(id, share) {
  if (!Object.hasOwn(list, id)) throw new Error(`No text for the metric ${id}`);
  if (id in levels && share == null) throw new Error(`The metric ${id} needs its share`);
  const [name, shows, computed] = list[id](share == null ? undefined : percent(share));
  return { id, name, shows, computed };
}

/** All metrics for Help. Those that need a share are told with an example of one. */
export const metrics = () => Object.keys(list).map(id => metricText(id, levels[id]));
