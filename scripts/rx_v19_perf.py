from rx_v19_common import Run
import rx_v18_perf as perf,rx_v18_metal as metal
perf.Run=metal.Run=Run
perf.perf()
perf.batch()
metal.run()
