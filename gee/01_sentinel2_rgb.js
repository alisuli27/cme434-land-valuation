// =====================================================================
//  CME434 Final Project - Step 1: recent Sentinel-2 RGB image of the study area
//  Paste into https://code.earthengine.google.com and press Run.
//  Group: Ali Suliman (2310213505), Ahmed Aldergham (2110213580)
//  Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab
// =====================================================================

// Kartepe (Kocaeli) - same bbox as config.yaml  [minLon, minLat, maxLon, maxLat]
var bbox = ee.Geometry.Rectangle([29.92, 40.58, 30.26, 40.82]);

// Optional: official district boundary from FAO GAUL level-2 (falls back to the bbox)
var gaul = ee.FeatureCollection('FAO/GAUL/2015/level2')
  .filter(ee.Filter.eq('ADM1_NAME', 'Kocaeli'))
  .filter(ee.Filter.stringContains('ADM2_NAME', 'Kartepe'));
var aoi = ee.Algorithms.If(gaul.size().gt(0), gaul.geometry(), bbox);
aoi = ee.Geometry(aoi);

// Most recent, least cloudy Sentinel-2 L2A scene of the last 4 months
var end = ee.Date(Date.now());
var start = end.advance(-4, 'month');
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(aoi)
  .filterDate(start, end)
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
  .sort('CLOUDY_PIXEL_PERCENTAGE');
// least cloudy acquisition day, then mosaic ALL tiles of that day so the whole area is covered
// (a single Sentinel-2 tile only covers part of the study area)
var best = ee.Image(s2.first());
var day = ee.Date(best.get('system:time_start')).update({hour: 0, minute: 0, second: 0});
var sameDay = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(aoi)
  .filterDate(day, day.advance(1, 'day'));
var img = sameDay.mosaic().set('CLOUDY_PIXEL_PERCENTAGE', best.get('CLOUDY_PIXEL_PERCENTAGE'),
                               'system:time_start', best.get('system:time_start'));
var date = day.format('YYYY-MM-dd');

print('Scenes found:', s2.size());
print('Tiles mosaicked:', sameDay.aggregate_array('system:index'));
print('Least cloudy tile:', best.id());
print('Image date (state this in the report):', date);
print('Cloud %:', img.get('CLOUDY_PIXEL_PERCENTAGE'));

var vis = {bands: ['B4', 'B3', 'B2'], min: 0, max: 3000, gamma: 1.2};
Map.centerObject(aoi, 11);
Map.addLayer(img.clip(aoi.buffer(2000)), vis, 'Sentinel-2 RGB');
Map.addLayer(ee.Image().paint(aoi, 0, 2), {palette: ['yellow']}, 'Study area');

// Annotation panel with title, date, names
date.evaluate(function (d) {
  var panel = ui.Panel({style: {position: 'bottom-left', padding: '8px'}});
  panel.add(ui.Label('Kartepe (Kocaeli) - Sentinel-2 L2A true colour (B4/B3/B2)', {fontWeight: 'bold'}));
  panel.add(ui.Label('Image date: ' + d));
  panel.add(ui.Label('CME434 - Ali Suliman, Ahmed Aldergham | Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab',
                     {fontSize: '11px'}));
  Map.add(panel);
});

// Export a georeferenced RGB (put the PNG/GeoTIFF screenshot in the report)
Export.image.toDrive({
  image: img.select(['B4', 'B3', 'B2']).visualize(vis).clip(aoi.buffer(2000)),
  description: 'kartepe_sentinel2_rgb',
  folder: 'CME434',
  region: aoi.buffer(2000).bounds(),
  scale: 10,
  crs: 'EPSG:32636',
  maxPixels: 1e10
});
