// =====================================================================
//  CME434 Final Project - Step 3: remote-sensing feature rasters
//  Exports one GeoTIFF per feature (EPSG:32636, 30 m) to Google Drive / CME434.
//  Download them and copy into  data/rasters/  (file names must stay as below).
//  The web application then computes the features LOCALLY - no GEE calls at runtime.
// =====================================================================

var region = ee.Geometry.Rectangle([29.92, 40.58, 30.26, 40.82]).buffer(3000).bounds();
var CRS = 'EPSG:32636';
var SCALE = 30;

// Use the listing collection window (+ previous months for a cloud-free median)
var start = '2026-05-01';
var end   = '2026-11-30';

// ---- Sentinel-2 L2A median with SCL cloud mask
function maskS2(img) {
  var scl = img.select('SCL');
  var ok = scl.neq(3).and(scl.neq(8)).and(scl.neq(9)).and(scl.neq(10)).and(scl.neq(11));
  return img.updateMask(ok).divide(10000).copyProperties(img, ['system:time_start']);
}
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(region).filterDate(start, end)
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 40))
  .map(maskS2).median();
var ndvi  = s2.normalizedDifference(['B8', 'B4']).rename('ndvi');
var ndbi  = s2.normalizedDifference(['B11', 'B8']).rename('ndbi');
var mndwi = s2.normalizedDifference(['B3', 'B11']).rename('mndwi');

// ---- VIIRS night lights, 12-month median
var viirs = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG')
  .filterDate(ee.Date(end).advance(-12, 'month'), end)
  .select('avg_rad').median().rename('viirs');

// ---- Copernicus DEM GLO-30 elevation and slope
var dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').filterBounds(region).select('DEM').mosaic()
  .setDefaultProjection('EPSG:4326', null, 30).rename('elevation');
var slope = ee.Terrain.slope(dem).rename('slope');

// ---- ESA WorldCover 2021 (class codes 10 tree, 40 cropland, 50 built-up, 80 water, ...)
var lc = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map').rename('landcover');

// ---- GHSL built-up surface change 2000 -> 2020 (m2 per 100 m cell)
var b2020 = ee.Image('JRC/GHSL/P2023A/GHS_BUILT_S/2020').select('built_surface');
var b2000 = ee.Image('JRC/GHSL/P2023A/GHS_BUILT_S/2000').select('built_surface');
var ghsl = b2020.subtract(b2000).rename('ghsl_built_change');

// ---- preview
Map.centerObject(region, 11);
Map.addLayer(ndvi, {min: -0.2, max: 0.8, palette: ['brown', 'white', 'green']}, 'NDVI');
Map.addLayer(viirs, {min: 0, max: 40}, 'VIIRS', false);
Map.addLayer(lc, {}, 'WorldCover', false);

function exp(img, name, isCategorical) {
  Export.image.toDrive({
    image: isCategorical ? img.toByte() : img.toFloat(),
    description: name, fileNamePrefix: name, folder: 'CME434',
    region: region, scale: SCALE, crs: CRS, maxPixels: 1e10,
    formatOptions: {cloudOptimized: true}
  });
}
// landcover uses the mode when resampling to 30 m
exp(ndvi, 'ndvi'); exp(ndbi, 'ndbi'); exp(mndwi, 'mndwi'); exp(viirs, 'viirs');
exp(dem, 'elevation'); exp(slope, 'slope'); exp(ghsl, 'ghsl_built_change');
exp(lc.reduceResolution({reducer: ee.Reducer.mode(), maxPixels: 1024})
      .reproject({crs: CRS, scale: SCALE}), 'landcover', true);

print('Go to the Tasks tab and click RUN on the 8 exports. Record the dates in the report:',
      'Sentinel-2 ' + start + ' / ' + end, 'VIIRS 12 months to ' + end, 'WorldCover 2021', 'GHSL 2000-2020');
